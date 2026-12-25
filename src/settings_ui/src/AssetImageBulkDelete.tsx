import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type KeyboardEvent, type MouseEvent } from "react";
import { Trash2 } from "lucide-react";
import { Badge, Modal } from "./components";
import { applyAssetChainRangeSelection } from "./assetBatch";
import type { AssetRecord } from "./asset";

export function formatBulkImageDeleteResult(result: AssetRecord): string {
  const deletedCount = Number.isFinite(Number(result.deleted_count))
    ? Number(result.deleted_count)
    : Array.isArray(result.deleted_filenames)
      ? result.deleted_filenames.length
      : 0;
  const failedCount = Array.isArray(result.failed) ? result.failed.length : 0;
  const folderRemoved = !!result.folder_removed;
  if (deletedCount <= 0) return "삭제할 이미지를 찾지 못했습니다.";
  if (folderRemoved) return `선택한 이미지 ${deletedCount}장을 삭제하고 빈 폴더도 함께 정리했습니다.`;
  if (failedCount > 0) return `선택한 이미지 ${deletedCount}장을 삭제했습니다. (${failedCount}장 삭제 실패)`;
  return `선택한 이미지 ${deletedCount}장을 삭제했습니다.`;
}

export function useAssetImageSelection({
  enabled,
  folderKey,
  imagesLoaded,
  allImages,
  visibleImages,
}: {
  enabled: boolean;
  folderKey: string;
  imagesLoaded: boolean;
  allImages: AssetRecord[];
  visibleImages: AssetRecord[];
}) {
  const [selecting, setSelecting] = useState(false);
  const [selectedFilenames, setSelectedFilenames] = useState<string[]>([]);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const anchorRef = useRef<string | null>(null);
  const shiftPressedRef = useRef(false);

  const visibleFilenames = useMemo(
    () => visibleImages.map(image => String(image.filename)),
    [visibleImages],
  );
  const visibleSignature = visibleFilenames.join("\0");
  const visibleFilenameSet = useMemo(() => new Set(visibleFilenames), [visibleSignature]);

  useEffect(() => {
    setSelecting(false);
    setSelectedFilenames([]);
    setConfirmOpen(false);
    anchorRef.current = null;
    shiftPressedRef.current = false;
  }, [enabled, folderKey]);

  useEffect(() => {
    if (!enabled) return;
    if (imagesLoaded && allImages.length === 0) {
      setSelecting(false);
      setSelectedFilenames([]);
      setConfirmOpen(false);
      anchorRef.current = null;
      return;
    }
    setSelectedFilenames(previous => {
      const next = previous.filter(name => visibleFilenameSet.has(name));
      return next.length === previous.length ? previous : next;
    });
    if (anchorRef.current && !visibleFilenameSet.has(anchorRef.current)) {
      anchorRef.current = null;
    }
  }, [enabled, imagesLoaded, allImages.length, visibleFilenameSet]);

  const selectedFilenameSet = useMemo(() => new Set(selectedFilenames), [selectedFilenames]);
  const selectedImages = useMemo(
    () => visibleImages.filter(image => selectedFilenameSet.has(String(image.filename))),
    [visibleImages, selectedFilenameSet],
  );
  const visibleNonRepFilenames = useMemo(
    () => visibleImages
      .filter(image => !image.is_representative)
      .map(image => String(image.filename)),
    [visibleImages],
  );
  const allVisibleSelected = visibleFilenames.length > 0
    && visibleFilenames.every(name => selectedFilenameSet.has(name));
  const allNonRepSelected = visibleNonRepFilenames.length > 0
    && selectedFilenames.length === visibleNonRepFilenames.length
    && visibleNonRepFilenames.every(name => selectedFilenameSet.has(name));

  const exitSelecting = useCallback(() => {
    setSelecting(false);
    setSelectedFilenames([]);
    setConfirmOpen(false);
    anchorRef.current = null;
    shiftPressedRef.current = false;
  }, []);

  const toggleSelecting = useCallback(() => {
    setSelecting(previous => !previous);
    setSelectedFilenames([]);
    setConfirmOpen(false);
    anchorRef.current = null;
    shiftPressedRef.current = false;
  }, []);

  const toggleImage = useCallback((filename: string, shiftKey: boolean, nextChecked?: boolean) => {
    const current = new Set(selectedFilenames.filter(name => visibleFilenameSet.has(name)));
    const desired = nextChecked ?? !current.has(filename);
    const result = applyAssetChainRangeSelection(
      current,
      visibleFilenames,
      filename,
      anchorRef.current,
      desired,
      shiftKey,
    );
    anchorRef.current = result.anchor;
    setSelectedFilenames(visibleFilenames.filter(name => result.selected.has(name)));
  }, [selectedFilenames, visibleFilenames, visibleFilenameSet]);

  const selectNonRepresentative = useCallback(() => {
    setSelectedFilenames(visibleNonRepFilenames);
    anchorRef.current = null;
  }, [visibleNonRepFilenames]);

  const selectAllVisible = useCallback(() => {
    setSelectedFilenames(visibleFilenames);
    anchorRef.current = null;
  }, [visibleFilenames]);

  const clearSelection = useCallback(() => {
    setSelectedFilenames([]);
    anchorRef.current = null;
  }, []);

  const removeFilenames = useCallback((removed: Iterable<string>) => {
    const removedSet = new Set(removed);
    if (!removedSet.size) return;
    setSelectedFilenames(previous => previous.filter(name => !removedSet.has(name)));
    if (anchorRef.current && removedSet.has(anchorRef.current)) {
      anchorRef.current = null;
    }
  }, []);

  const onCheckboxLabelMouseDown = useCallback((event: MouseEvent<HTMLLabelElement>) => {
    shiftPressedRef.current = event.shiftKey;
    if (event.shiftKey) event.preventDefault();
  }, []);

  const onCheckboxKeyDown = useCallback((event: KeyboardEvent<HTMLInputElement>) => {
    shiftPressedRef.current = event.shiftKey;
  }, []);

  const onCheckboxChange = useCallback((filename: string, event: ChangeEvent<HTMLInputElement>) => {
    const shift = shiftPressedRef.current;
    shiftPressedRef.current = false;
    toggleImage(filename, shift, event.target.checked);
  }, [toggleImage]);

  return {
    selecting,
    selectedFilenames,
    selectedFilenameSet,
    selectedImages,
    visibleNonRepFilenames,
    allVisibleSelected,
    allNonRepSelected,
    confirmOpen,
    setConfirmOpen,
    toggleSelecting,
    exitSelecting,
    toggleImage,
    selectNonRepresentative,
    selectAllVisible,
    clearSelection,
    removeFilenames,
    onCheckboxLabelMouseDown,
    onCheckboxKeyDown,
    onCheckboxChange,
  };
}

export function AssetImageSelectionBar({
  totalCount,
  visibleCount,
  selectedCount,
  nonRepCount,
  filtered,
  allVisibleSelected,
  allNonRepSelected,
  busy,
  onSelectNonRep,
  onSelectAll,
  onClear,
  onDelete,
  onExit,
}: {
  totalCount: number;
  visibleCount: number;
  selectedCount: number;
  nonRepCount: number;
  filtered: boolean;
  allVisibleSelected: boolean;
  allNonRepSelected: boolean;
  busy: boolean;
  onSelectNonRep: () => void;
  onSelectAll: () => void;
  onClear: () => void;
  onDelete: () => void;
  onExit: () => void;
}) {
  return <div className="asset-image-selection-bar" role="region" aria-label="이미지 다중 선택">
    <div className="asset-image-selection-controls">
      <span className="asset-image-selection-count" role="status">
        {filtered
          ? `검색 ${visibleCount}장 중 ${selectedCount}장 선택`
          : `전체 ${totalCount}장 중 ${selectedCount}장 선택`}
      </span>
      <button type="button" className="button secondary" disabled={busy || nonRepCount === 0 || allNonRepSelected} onClick={onSelectNonRep}>대표 제외 선택</button>
      <button type="button" className="button secondary" disabled={busy || visibleCount === 0 || allVisibleSelected} onClick={onSelectAll}>전체 선택</button>
      <button type="button" className="button secondary" disabled={busy || selectedCount === 0} onClick={onClear}>선택 해제</button>
      <span className="field-help asset-image-selection-hint">이미지 클릭으로 선택 · Shift+클릭 범위 선택</span>
    </div>
    <div className="asset-image-selection-actions">
      <button type="button" className="button danger" disabled={busy || selectedCount === 0} onClick={onDelete}><Trash2 size={14} aria-hidden="true" />선택 삭제{selectedCount > 0 && ` (${selectedCount})`}</button>
      <button type="button" className="button secondary" disabled={busy} onClick={onExit}>선택 종료</button>
    </div>
  </div>;
}

export function AssetImageBulkDeleteModal({
  title,
  locationLabel,
  images,
  allImagesCount,
  busy,
  error,
  imageUrl,
  onClose,
  onConfirm,
}: {
  title: string;
  locationLabel: string;
  images: AssetRecord[];
  allImagesCount: number;
  busy: boolean;
  error: string;
  imageUrl: (image: AssetRecord) => string;
  onClose: () => void;
  onConfirm: () => void;
}) {
  const hasRepresentative = images.some(image => !!image.is_representative);
  const removesAllImages = allImagesCount > 0 && images.length >= allImagesCount;
  return <Modal title={title} className="asset-delete-modal asset-bulk-delete-modal" backgroundable={false} closeDisabled={busy} onClose={onClose}>
    <div className="asset-bulk-delete-body">
      <p className="asset-delete-question">선택한 이미지 {images.length}장을 삭제할까요?</p>
      <p className="asset-delete-filename">{locationLabel}</p>
      {hasRepresentative && <p className="settings-feedback error" role="alert">선택한 항목에 대표 이미지가 포함되어 있습니다. 삭제하면 이 폴더의 대표 설정도 함께 해제됩니다.</p>}
      <p className="field-help">
        {removesAllImages
          ? "이 폴더의 모든 이미지와 관련 파일이 삭제되며 빈 폴더도 함께 정리됩니다."
          : "선택한 이미지와 관련 프롬프트·보조 파일이 함께 삭제됩니다."}
        {" "}삭제 후에는 되돌릴 수 없습니다.
      </p>
      <ul className="asset-bulk-delete-list" aria-label="삭제 대상 이미지 목록">
        {images.map(image => <li key={image.filename}>
          <img src={imageUrl(image)} alt="" />
          <span title={image.filename}>{image.filename}</span>
          {image.is_representative && <Badge tone="rose">대표</Badge>}
        </li>)}
      </ul>
      {error && <p className="settings-feedback error" role="alert">{error}</p>}
    </div>
    <div className="modal-actions">
      <button type="button" className="button secondary" autoFocus disabled={busy} onClick={onClose}>취소</button>
      <button type="button" className="button danger" disabled={busy || !images.length} onClick={onConfirm}><Trash2 size={15} aria-hidden="true" />{busy ? "삭제 중…" : `${images.length}장 삭제`}</button>
    </div>
  </Modal>;
}
