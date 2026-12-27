import React, { useState } from 'react'
import { Eye, EyeOff } from 'lucide-react'
import PhotoZoom from './PhotoZoom'
import { VIEWS, ViewTabs, imagePath, total } from './views'

export const LESION_MARKS = {
  comedone: [
    'Nhân mụn',
    '#1672db',
    'Lỗ chân lông bít tắc (mụn đầu đen hoặc đầu trắng), chưa sưng đỏ.',
  ],
  papule: ['Sẩn viêm', '#d61d58', 'Nốt sưng đỏ nhỏ nổi trên bề mặt da, thường hơi đau khi chạm.'],
  pustule: ['Mụn mủ', '#914600', 'Nốt viêm có đầu mủ trắng hoặc vàng ở giữa, không nên tự nặn.'],
  nodule: [
    'Nốt / nang',
    '#913acb',
    'Khối viêm lớn nằm sâu dưới da, dễ để lại sẹo nếu xử lý sai cách.',
  ],
  lesion: ['Tổn thương', '#147967', 'Vùng tổn thương được phát hiện trên ảnh.'],
  dark_spot: [
    'Vết thâm',
    '#724228',
    'Vùng sậm màu còn lại sau khi mụn đã xẹp, không phải mụn viêm mới.',
  ],
}

const FILTER_ORDER = ['comedone', 'papule', 'pustule', 'nodule', 'lesion', 'dark_spot']

const ScanPhoto = React.memo(function ScanPhoto({
  visit,
  visitId,
  vision: propVision,
  width: propWidth,
  height: propHeight,
  createdAt: propCreatedAt,
  embedded = false,
}) {
  const [visible, setVisible] = useState(true)
  const [view, setView] = useState('chinh_dien')
  const [activeType, setActiveType] = useState('all')

  const v = propVision || visit?.vision || {}
  const id = visitId || visit?.id || ''
  const createdAt = propCreatedAt || visit?.created_at

  const views = VIEWS.filter(([key]) => key === 'chinh_dien' || Boolean(v.views?.[key]))
  const activeView = views.some(([key]) => key === view) ? view : 'chinh_dien'
  const shown = activeView === 'chinh_dien' ? v : v.views?.[activeView] || v
  const [width, height] = shown.image_size || [
    propWidth ?? visit?.width ?? 640,
    propHeight ?? visit?.height ?? 480,
  ]

  const spots = [...(shown.lesions || []), ...(shown.dark_spots || [])]
  // Vết thâm chỉ đếm trên ảnh chính diện, vì chưa gộp theo vùng.
  const counts = { ...(v.counts_by_type || {}), dark_spot: v.dark_spots?.length || 0 }
  const viewTypes = new Set(spots.map((s) => s.type || 'lesion'))
  const filterTypes = FILTER_ORDER.filter((key) => (counts[key] || 0) > 0 || viewTypes.has(key))

  const effectiveFilter =
    activeType !== 'all' && filterTypes.includes(activeType) ? activeType : 'all'
  const displayedSpots =
    effectiveFilter === 'all'
      ? spots
      : spots.filter((s) => (s.type || 'lesion') === effectiveFilter)

  const padding = Math.max(width, height) / 320
  const activeInfo = effectiveFilter !== 'all' ? LESION_MARKS[effectiveFilter] : null

  function selectFilter(key) {
    setActiveType((current) => (key === 'all' || current === key ? 'all' : key))
    if (!visible) setVisible(true)
  }

  return (
    <div className="scan-photo-wrap">
      <ViewTabs views={views} value={activeView} onChange={setView} />
      <div className="scan-photo">
        <PhotoZoom key={activeView} src={imagePath(id, activeView)} label="đã lưu">
          {visible && displayedSpots.length > 0 && (
            <svg
              viewBox={`0 0 ${width} ${height}`}
              aria-label="Vị trí tổn thương và vết thâm"
              role="img"
            >
              {displayedSpots.map(({ box: [x0, y0, x1, y1], type }, i) => {
                const [label, color] = LESION_MARKS[type] || LESION_MARKS.lesion
                return (
                  <rect
                    key={i}
                    x={x0 - padding}
                    y={y0 - padding}
                    width={x1 - x0 + 2 * padding}
                    height={y1 - y0 + 2 * padding}
                    rx={padding}
                    fill="none"
                    stroke={color}
                    vectorEffect="non-scaling-stroke"
                  >
                    <title>{label}</title>
                  </rect>
                )
              })}
            </svg>
          )}
        </PhotoZoom>
      </div>

      {spots.length > 0 && (
        <button
          type="button"
          className="mark-toggle"
          aria-pressed={visible}
          onClick={() => setVisible((prev) => !prev)}
        >
          {visible ? <EyeOff size={17} aria-hidden="true" /> : <Eye size={17} aria-hidden="true" />}
          {visible ? 'Ẩn đánh dấu' : 'Hiện đánh dấu'}
        </button>
      )}

      {filterTypes.length > 0 && (
        <div className="lesion-filter">
          <div className="filter-chips" role="group" aria-label="Lọc đánh dấu theo loại tổn thương">
            <button
              type="button"
              className="filter-chip"
              aria-pressed={effectiveFilter === 'all'}
              onClick={() => selectFilter('all')}
            >
              Tất cả
            </button>
            {filterTypes.map((key) => {
              const [label, color] = LESION_MARKS[key] || [key, LESION_MARKS.lesion[1]]
              const countNum = counts[key] || 0
              return (
                <button
                  key={key}
                  type="button"
                  className="filter-chip"
                  aria-pressed={effectiveFilter === key}
                  onClick={() => selectFilter(key)}
                >
                  <i style={{ backgroundColor: color }} aria-hidden="true" />
                  <span>{label}</span>
                  <b className="tabular-nums">{countNum}</b>
                </button>
              )
            })}
          </div>
          {activeInfo && (
            <p className="filter-note">
              <b>{activeInfo[0]}:</b> {activeInfo[2]}
              {displayedSpots.length === 0 &&
                ' (Góc chụp đang xem không có đánh dấu thuộc loại này.)'}
            </p>
          )}
        </div>
      )}

      {!embedded && (
        <>
          <h2 className="tabular-nums">{total(v)} tổn thương</h2>
          {views.length > 1 && (
            <small>
              Gộp từ {views.length} ảnh, mỗi vùng mặt chỉ đếm trên một ảnh. Số khung trên từng ảnh
              có thể khác tổng này.
            </small>
          )}
          {createdAt && (
            <p className="tabular-nums">{new Date(createdAt).toLocaleString('vi-VN')}</p>
          )}
          <details className="lesion-counts">
            <summary>Số lượng theo loại</summary>
            {Object.entries(counts).map(([key, n]) => {
              if (key === 'dark_spot' && !n) return null
              const [label, color] = LESION_MARKS[key] || [key, LESION_MARKS.lesion[1]]
              return (
                <div className="tally" key={key}>
                  <span>
                    <i style={{ backgroundColor: color }} aria-hidden="true" />
                    {label}
                  </span>
                  <b className="tabular-nums">{n}</b>
                </div>
              )
            })}
          </details>
        </>
      )}
    </div>
  )
})

export default ScanPhoto
