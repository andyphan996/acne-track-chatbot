import React from 'react'

// Tên góc theo má nhìn rõ, là má của người được chụp. Trùng mã với tracking/pose.py.
export const VIEWS = [
  ['chinh_dien', 'Chính diện'],
  ['trai', 'Má trái'],
  ['phai', 'Má phải'],
]
export const hasView = (visit, view) => view === 'chinh_dien' || !!visit.vision.views?.[view]
export const imagePath = (id, view = 'chinh_dien') =>
  '/api/scans/' + encodeURIComponent(id) + '/image' + (view === 'chinh_dien' ? '' : '?view=' + view)
export const total = (vision) =>
  Object.values(vision.counts_by_type ?? {}).reduce((sum, n) => sum + n, 0)

export function ViewTabs({ views, value, onChange, disabled, label = 'Góc chụp', done = {} }) {
  if (views.length < 2) return null
  return (
    <div className="view-tabs" role="group" aria-label={label}>
      {views.map(([key, name]) => (
        <button
          key={key}
          type="button"
          aria-pressed={value === key}
          disabled={disabled}
          onClick={() => onChange(key)}
        >
          {name}
          {done[key] && <span aria-label="đã có ảnh"> ✓</span>}
        </button>
      ))}
    </div>
  )
}
