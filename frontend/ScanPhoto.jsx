import React, { useState } from 'react'
import PhotoZoom from './PhotoZoom'
import { Eye, EyeOff } from 'lucide-react'

const marks = {
  comedone: ['Nhân mụn', '#1672db'],
  papule: ['Sẩn viêm', '#d61d58'],
  pustule: ['Mụn mủ', '#914600'],
  nodule: ['Nốt / nang', '#913acb'],
  lesion: ['Tổn thương', '#147967'],
  dark_spot: ['Vết thâm', '#724228'],
}

export default function ScanPhoto({ visit }) {
  const [visible, setVisible] = useState(true)
  const v = visit.vision
  const [width, height] = v.image_size || [visit.width, visit.height]
  const spots = [...v.lesions, ...(v.dark_spots || [])]
  const counts = { ...v.counts_by_type, dark_spot: v.dark_spots?.length || 0 }
  const padding = Math.max(width, height) / 320
  return (
    <>
      <div className="scan-photo">
        <PhotoZoom src={'/api/scans/' + visit.id + '/image'} label="đã lưu">
          {visible && spots.length > 0 && (
            <svg
              viewBox={`0 0 ${width} ${height}`}
              aria-label="Vị trí tổn thương và vết thâm"
              role="img"
            >
              {spots.map(({ box: [x0, y0, x1, y1], type }, i) => {
                const [label, color] = marks[type] || marks.lesion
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
        <button className="mark-toggle" aria-pressed={visible} onClick={() => setVisible(!visible)}>
          {visible ? <EyeOff size={17} /> : <Eye size={17} />}
          {visible ? 'Ẩn đánh dấu' : 'Hiện đánh dấu'}
        </button>
      )}
      <h2>{v.lesions.length} tổn thương</h2>
      <p>{new Date(visit.created_at).toLocaleString('vi-VN')}</p>
      <details className="lesion-counts">
        <summary>Số lượng theo loại</summary>
        {Object.entries(counts).map(([key, n]) => {
          if (key === 'dark_spot' && !n) return null
          const [label, color] = marks[key] || [key, marks.lesion[1]]
          return (
            <div className="tally" key={key}>
              <span>
                <i style={{ backgroundColor: color }} />
                {label}
              </span>
              <b>{n}</b>
            </div>
          )
        })}
      </details>
    </>
  )
}
