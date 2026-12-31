"""Background reachability check for the random address (Cloudflare Quick Tunnel).

A new hostname can be missing from DNS for minutes after cloudflared registers.
Asking a caching resolver during that time stores "does not exist" there, so the
hostname is looked up only on the zone's authoritative servers, and the HTTP
request connects to the addresses they return without the system resolver.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import socket
import ssl
import struct
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import aiohttp
from aiohttp.abc import AbstractResolver

ZONE = "trycloudflare.com"
ZONE_NAME_SERVERS = ("kevin.ns.cloudflare.com", "marjory.ns.cloudflare.com")
HEALTH_PATH = "/api/illustration_context/bridge/health"
HEALTH_SERVICE = "illustration_context_bridge"
DNS_TIMEOUT = 3.0
HTTP_TIMEOUT = 10.0
HEALTH_BODY_LIMIT = 64 * 1024
WAIT_LIMIT = 1200.0  # A new address that is still failing after this is reported as unreachable.
CONFIRMATIONS = 3  # One failed check never changes the state.
RECHECK_INTERVAL = 300.0
MANUAL_CHECK_INTERVAL = 10.0
_DNS_A = 1
_DNS_SOA = 6


class CannotVerify(Exception):
    """The check itself did not work, so it says nothing about the address."""


class _DnsReply(asyncio.DatagramProtocol):
    def __init__(self, query_id: bytes, reply: asyncio.Future) -> None:
        self.query_id = query_id
        self.reply = reply

    def datagram_received(self, data, addr) -> None:
        if data[:2] == self.query_id and not self.reply.done():
            self.reply.set_result(data)

    def error_received(self, exc) -> None:
        if not self.reply.done():
            self.reply.set_exception(exc)


def _skip_dns_name(data: bytes, offset: int) -> int:
    while data[offset]:
        if data[offset] & 0xC0:
            return offset + 2
        offset += data[offset] + 1
    return offset + 1


def _parse_authoritative_answers(data: bytes, record_type: int) -> list[bytes]:
    """Return matching record data; an empty list means the record does not exist."""
    try:
        _, flags, questions, answers, _, _ = struct.unpack_from(">6H", data)
        # A reply without the authoritative bit came from a cache or an interceptor.
        if not flags & 0x8000 or not flags & 0x0400 or flags & 0x0200:
            raise CannotVerify("DNS reply is not authoritative")
        if flags & 0x000F not in (0, 3):
            raise CannotVerify(f"DNS rcode={flags & 0x000F}")
        offset = 12
        for _ in range(questions):
            offset = _skip_dns_name(data, offset) + 4
        found = []
        for _ in range(answers):
            offset = _skip_dns_name(data, offset)
            answer_type, _, _, length = struct.unpack_from(">HHIH", data, offset)
            offset += 10
            if answer_type == record_type:
                found.append(data[offset:offset + length])
            offset += length
        return found
    except (IndexError, struct.error) as exc:
        raise CannotVerify("malformed DNS reply") from exc


async def _ask_name_server(address: str, name: str, record_type: int) -> list[bytes]:
    loop = asyncio.get_running_loop()
    query_id = secrets.token_bytes(2)
    labels = b"".join(bytes([len(label)]) + label.encode("ascii") for label in name.split("."))
    # Recursion is not requested, so a resolver in between has no reason to look it up.
    query = query_id + struct.pack(">5H", 0, 1, 0, 0, 0) + labels + b"\0" + struct.pack(">2H", record_type, 1)
    reply = loop.create_future()
    transport, _ = await loop.create_datagram_endpoint(
        lambda: _DnsReply(query_id, reply), remote_addr=(address, 53),
    )
    try:
        transport.sendto(query)
        return _parse_authoritative_answers(await asyncio.wait_for(reply, DNS_TIMEOUT), record_type)
    finally:
        transport.close()


async def lookup_addresses(host: str) -> list[str]:
    """Addresses published for host; empty while the zone has no record for it."""
    loop = asyncio.get_running_loop()
    error: Exception | None = None
    for name_server in ZONE_NAME_SERVERS:
        try:
            # The name servers' own names always exist, so the system resolver is safe here.
            info = await asyncio.wait_for(
                loop.getaddrinfo(name_server, 53, family=socket.AF_INET, type=socket.SOCK_DGRAM), DNS_TIMEOUT,
            )
            address = info[0][4][0]
            # Send the new hostname only after confirming that port 53 really reaches the zone.
            if not await _ask_name_server(address, ZONE, _DNS_SOA):
                raise CannotVerify("zone SOA is missing")
            return [socket.inet_ntoa(record) for record in await _ask_name_server(address, host, _DNS_A)]
        except (CannotVerify, OSError, asyncio.TimeoutError) as exc:
            error = exc
    raise CannotVerify(f"authoritative DNS failed: {type(error).__name__}: {error}")


class _PublishedAddresses(AbstractResolver):
    def __init__(self, addresses: list[str]) -> None:
        self.addresses = addresses

    async def resolve(self, host, port=0, family=socket.AF_INET):
        return [{"hostname": host, "host": address, "port": port, "family": socket.AF_INET,
                 "proto": 0, "flags": socket.AI_NUMERICHOST} for address in self.addresses]

    async def close(self) -> None:
        pass


async def _read_limited(response: aiohttp.ClientResponse) -> bytes | None:
    """Return the body, or None when it is larger than any valid health response."""
    body = bytearray()
    async for chunk in response.content.iter_chunked(HEALTH_BODY_LIMIT):
        body += chunk
        if len(body) > HEALTH_BODY_LIMIT:
            return None
    return bytes(body)


def _is_health_response(body: bytes | None) -> bool:
    try:
        payload = json.loads(body or b"")
    except ValueError:
        return False
    return isinstance(payload, dict) and payload.get("ok") is True and payload.get("service") == HEALTH_SERVICE


async def probe_address(url: str, ssl_context: ssl.SSLContext) -> tuple[bool, str]:
    """Return (reachable, reason). Raises CannotVerify when nothing can be concluded."""
    host = urlsplit(url).hostname or ""
    if not host.endswith("." + ZONE):
        raise CannotVerify("unexpected hostname")
    addresses = await lookup_addresses(host)
    if not addresses:
        return False, "no DNS record"
    connector = aiohttp.TCPConnector(resolver=_PublishedAddresses(addresses), ssl=ssl_context)
    timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT * 2, connect=HTTP_TIMEOUT, sock_read=HTTP_TIMEOUT)
    try:
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            async with session.get(url + HEALTH_PATH, allow_redirects=False) as response:
                reason = f"HTTP {response.status}"
                if response.status == 200:
                    if _is_health_response(await _read_limited(response)):
                        return True, "health confirmed"
                    reason = "unexpected health response"
                # A proxy or web filter in between can answer with its own error page.
                if "CF-RAY" not in response.headers and response.headers.get("Server", "").lower() != "cloudflare":
                    raise CannotVerify(f"{reason}, not from Cloudflare")
                return False, reason
    except aiohttp.SocketTimeoutError:
        return False, "no response"
    except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as exc:
        # Failing to connect or verify TLS can be this PC's network, not the address.
        raise CannotVerify(f"{type(exc).__name__}: {exc}") from exc


@dataclass
class _Check:
    url: str
    started_at: float
    state: str = "pending"
    reachable_after: float | None = None
    last_checked_at: float | None = None
    recent_failures: list[str] = field(default_factory=list)
    attempts: int = 0
    last_started_at: float | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None

    def waited(self) -> float:
        return time.monotonic() - self.started_at if self.reachable_after is None else self.reachable_after


class TunnelReachability:
    """Checks one issued address at a time; each address keeps its own result."""

    def __init__(self, current_url, ssl_context_factory=ssl.create_default_context) -> None:
        self._current_url = current_url
        self._ssl_context_factory = ssl_context_factory
        self._ssl_context: ssl.SSLContext | None = None
        self._check: _Check | None = None

    def start(self, url: str) -> None:
        check = self._check
        if check is not None and check.url == url and check.task is not None and not check.task.done():
            return
        self.stop()
        self._check = check = _Check(url=url, started_at=time.monotonic())
        check.task = asyncio.create_task(self._run(check))

    def stop(self) -> asyncio.Task | None:
        """Cancel without waiting, so stopping an address is never delayed."""
        check, self._check = self._check, None
        if check is None or check.task is None:
            return None
        check.task.cancel()
        return check.task

    def check_now(self) -> None:
        """Bring the next check forward without waiting for its result."""
        check = self._check
        if check is None:
            return
        last_started_at = check.started_at if check.last_started_at is None else check.last_started_at
        if time.monotonic() - last_started_at >= MANUAL_CHECK_INTERVAL:
            check.wake.set()

    async def close(self, _app=None) -> None:
        task = self.stop()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    def snapshot(self, url: str | None) -> dict | None:
        check = self._check
        if check is None or check.url != url:
            return None
        return {
            "state": check.state,
            "waited_seconds": int(check.waited()),
            "last_checked_at": check.last_checked_at,
            "was_reachable": check.reachable_after is not None,
        }

    @staticmethod
    def _delay(check: _Check) -> float:
        backoff = 1.5 ** min(check.attempts, 10)
        if check.state == "pending":
            return min(30.0, 5.0 * backoff)
        if check.state == "reachable":
            return 20.0 if check.recent_failures else RECHECK_INTERVAL
        return min(180.0, 30.0 * backoff)

    async def _run(self, check: _Check) -> None:
        while True:
            try:
                await asyncio.wait_for(check.wake.wait(), self._delay(check))
            except asyncio.TimeoutError:
                pass
            check.last_started_at = time.monotonic()
            try:
                if await self._current_url() != check.url:
                    if self._check is check:
                        self._check = None
                    return
                if self._ssl_context is None:
                    self._ssl_context = await asyncio.to_thread(self._ssl_context_factory)
                reachable, reason = await probe_address(check.url, self._ssl_context)
                result = "reachable" if reachable else "unreachable"
            except Exception as exc:
                result, reason = "unverified", str(exc) or type(exc).__name__
            self._apply(check, result, reason)
            check.wake.clear()

    def _apply(self, check: _Check, result: str, reason: str) -> None:
        if self._check is not check:
            return
        check.last_checked_at = time.time()
        check.attempts += 1
        state = check.state
        if result == "reachable":
            check.recent_failures.clear()
            if check.reachable_after is None:
                check.reachable_after = check.waited()
            state = result
        else:
            recent = check.recent_failures = [*check.recent_failures, result][-CONFIRMATIONS * 2:]
            waiting = check.reachable_after is None and check.waited() < WAIT_LIMIT
            if recent[-CONFIRMATIONS:] == [result] * CONFIRMATIONS:
                state = "pending" if result == "unreachable" and waiting else result
            elif len(recent) == CONFIRMATIONS * 2 and (state == "reachable" or state == "pending" and not waiting):
                # Mixed results: only a clear majority of real failures counts against the address.
                state = "unreachable" if recent.count("unreachable") > CONFIRMATIONS else "unverified"
        if state != check.state:
            print(f"[TUNNEL] 랜덤 주소 접속 확인: {check.state} -> {state} "
                  f"(대기 {int(check.waited())}초, {reason})")
            check.state = state
            check.attempts = 0
