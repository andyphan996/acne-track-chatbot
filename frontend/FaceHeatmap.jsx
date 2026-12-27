import React from 'react'

export const REGION_NAMES = {
  tran: 'Trán',
  ma_trai: 'Má trái',
  ma_phai: 'Má phải',
  mui: 'Mũi',
  cam: 'Cằm',
}

// Vị trí các vùng khớp hướng ảnh chụp chính diện không lật gương:
// má phải của người chụp ở bên trái hình, má trái của người chụp ở bên phải hình.
const ZONES = [
  {
    key: 'tran',
    label: 'Trán',
    d: 'M48 64 C52 34 78 22 110 22 C142 22 168 34 172 64 C173 71 167 76 159 76 L61 76 C53 76 47 71 48 64 Z',
    tx: 110,
    ty: 48,
    ly: 63,
  },
  {
    key: 'ma_phai',
    label: 'Má phải',
    d: 'M36 112 C37 104 45 102 54 104 L79 110 C84 111 86 116 86 122 L84 168 C83 176 77 183 68 186 C52 184 40 168 36 146 C34 134 34 122 36 112 Z',
    tx: 60,
    ty: 141,
    ly: 156,
  },
  {
    key: 'mui',
    label: 'Mũi',
    d: 'M100 94 C100 90 104 88 110 88 C116 88 120 90 120 94 L128 148 C129 156 121 162 110 162 C99 162 91 156 92 148 Z',
    tx: 110,
    ty: 127,
    ly: 142,
  },
  {
    key: 'ma_trai',
    label: 'Má trái',
    d: 'M184 112 C183 104 175 102 166 104 L141 110 C136 111 134 116 134 122 L136 168 C137 176 143 183 152 186 C168 184 180 168 184 146 C186 134 186 122 184 112 Z',
    tx: 160,
    ty: 141,
    ly: 156,
  },
  {
    key: 'cam',
    label: 'Cằm',
    d: 'M78 184 C88 179 100 177 110 177 C120 177 132 179 142 184 C149 188 152 196 148 206 C141 225 127 238 110 238 C93 238 79 225 72 206 C68 196 71 188 78 184 Z',
    tx: 110,
    ty: 205,
    ly: 220,
  },
]

function countColors(value, max) {
  if (!value || max <= 0) {
    return { fill: '#eef3ee', stroke: '#cad8cf', text: '#4a6258' }
  }
  const ratio = value / max
  if (ratio <= 0.35) return { fill: '#d6ecde', stroke: '#8ec0a4', text: '#143c2f' }
  if (ratio <= 0.65) return { fill: '#88c5a5', stroke: '#4d9875', text: '#0f3025' }
  if (ratio <= 0.85) return { fill: '#23795d', stroke: '#175a45', text: '#ffffff' }
  return { fill: '#17624d', stroke: '#0f4435', text: '#ffffff' }
}

function deltaColors(delta) {
  if (delta < 0) {
    return Math.abs(delta) >= 3
      ? { fill: '#1b7a5b', stroke: '#125841', text: '#ffffff' }
      : { fill: '#d6efe1', stroke: '#7ab998', text: '#124635' }
  }
  if (delta > 0) {
    return delta >= 3
      ? { fill: '#bf422c', stroke: '#922e1d', text: '#ffffff' }
      : { fill: '#fce3db', stroke: '#df947d', text: '#86291a' }
  }
  return { fill: '#eef2ee', stroke: '#ccd8cf', text: '#4a6258' }
}

function formatDelta(delta) {
  if (delta > 0) return `+${delta}`
  return String(delta)
}

const FaceHeatmap = React.memo(function FaceHeatmap({
  mode = 'count',
  counts,
  byRegion,
  className = '',
}) {
  const isDelta = mode === 'delta'
  const values = {}
  for (const { key } of ZONES) {
    if (isDelta) {
      values[key] = Number(byRegion?.[key]?.delta ?? 0)
    } else {
      values[key] = Number(counts?.[key] ?? 0)
    }
  }

  const maxCount = isDelta ? 0 : Math.max(0, ...Object.values(values))
  const topRegions = isDelta
    ? []
    : ZONES.filter(({ key }) => maxCount > 0 && values[key] === maxCount)

  const summaryParts = ZONES.map(({ key, label }) =>
    isDelta ? `${label} ${formatDelta(values[key])}` : `${label} ${values[key]}`,
  )
  const ariaLabel = isDelta
    ? `Bản đồ thay đổi 5 vùng khuôn mặt: ${summaryParts.join(', ')}`
    : `Bản đồ mật độ 5 vùng khuôn mặt: ${summaryParts.join(', ')}`

  return (
    <div className={`face-heatmap ${isDelta ? 'is-delta' : 'is-count'} ${className}`.trim()}>
      <svg viewBox="0 0 220 256" role="img" aria-label={ariaLabel} className="face-heatmap-svg">
        <path
          d="M110 12 C164 12 196 54 196 118 C196 184 162 246 110 246 C58 246 24 184 24 118 C24 54 56 12 110 12 Z"
          fill="#fbfcfa"
          stroke="#cfdcd3"
          strokeWidth="1.5"
        />
        <g aria-hidden="true" fill="none" stroke="#8ea79a" strokeWidth="1.4" strokeLinecap="round">
          <path d="M56 86 Q72 80 88 85" />
          <path d="M132 85 Q148 80 164 86" />
          <path d="M62 95 Q74 91 85 95" />
          <path d="M135 95 Q146 91 158 95" />
          <path d="M97 170 Q110 175 123 170" />
        </g>
        {ZONES.map((zone) => {
          const val = values[zone.key]
          const palette = isDelta ? deltaColors(val) : countColors(val, maxCount)
          const textVal = isDelta ? formatDelta(val) : String(val)
          const zoneTitle = isDelta
            ? `${zone.label}: thay đổi ${textVal}`
            : `${zone.label}: ${val} tổn thương`
          return (
            <g key={zone.key} className="hm-zone">
              <title>{zoneTitle}</title>
              <path
                d={zone.d}
                fill={palette.fill}
                stroke={palette.stroke}
                strokeWidth="1.4"
                strokeLinejoin="round"
              />
              <text
                x={zone.tx}
                y={zone.ty}
                textAnchor="middle"
                fill={palette.text}
                className="hm-num"
              >
                {textVal}
              </text>
              <text
                x={zone.tx}
                y={zone.ly}
                textAnchor="middle"
                fill={palette.text}
                className="hm-lbl"
              >
                {zone.label}
              </text>
            </g>
          )
        })}
      </svg>

      {isDelta ? (
        <div className="hm-legend" aria-hidden="true">
          <span>
            <i className="hm-dot hm-down" />
            Giảm
          </span>
          <span>
            <i className="hm-dot hm-flat" />
            Giữ nguyên
          </span>
          <span>
            <i className="hm-dot hm-up" />
            Tăng
          </span>
        </div>
      ) : (
        <p className="hm-callout">
          {maxCount > 0 ? (
            <>
              Tập trung cao nhất:{' '}
              <b>
                {topRegions.map((r) => r.label).join(', ')} ({maxCount} nốt)
              </b>
            </>
          ) : (
            'Chưa ghi nhận tổn thương phân bố theo vùng.'
          )}
        </p>
      )}
      <small className="hm-note">Má trái/phải của bạn (khớp hướng ảnh chụp).</small>
    </div>
  )
})

export default FaceHeatmap
