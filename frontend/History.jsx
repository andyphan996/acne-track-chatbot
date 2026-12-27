import React, { useEffect, useState, useRef, useId } from 'react'
import {
  Camera,
  CalendarCheck,
  Printer,
  Trash2,
  ArrowRight,
  MessageSquareText,
  Sparkles,
} from 'lucide-react'
import './history.css'
import PhotoZoom from './PhotoZoom'
import FaceHeatmap, { REGION_NAMES } from './FaceHeatmap'
import BeforeAfterSlider from './BeforeAfterSlider'
import { daysBetweenDates, nextStepGuidance, recommendCadence, treatmentWeeks } from './cadence'
import { VIEWS, ViewTabs, hasView, imagePath, total } from './views'
import { nextReminder, readLocal, writeLocal } from './local'

const statuses = {
  cai_thien: 'Cải thiện',
  on_dinh: 'Ổn định',
  xau_di: 'Xấu đi',
  khong_dap_ung: 'Không đáp ứng',
}
const levels = { nhe: 'Nhẹ', trung_binh: 'Trung bình', nang: 'Nặng', rat_nang: 'Rất nặng' }
const path = (v) => '/api/scans/' + encodeURIComponent(v.id)
const count = (v) => total(v.vision)
const when = (v) =>
  new Date(v.created_at).toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
const shortDay = (v) =>
  new Date(v.created_at).toLocaleDateString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
  })

// A local calendar file keeps photos, visit IDs and results out of the reminder.
function saveReminder(date) {
  const utc = (t) =>
    t
      .toISOString()
      .replace(/[-:]/g, '')
      .replace(/\.\d+Z$/, 'Z')
  const content = [
    'BEGIN:VCALENDAR',
    'VERSION:2.0',
    'PRODID:-//AcneTrack//VI',
    'BEGIN:VEVENT',
    `UID:${Date.now()}@acnetrack.local`,
    `DTSTAMP:${utc(new Date())}`,
    `DTSTART:${utc(date)}`,
    'DURATION:PT10M',
    'SUMMARY:Chụp ảnh theo dõi da',
    'BEGIN:VALARM',
    'TRIGGER:PT0S',
    'ACTION:DISPLAY',
    'DESCRIPTION:Chụp ảnh theo dõi da',
    'END:VALARM',
    'END:VEVENT',
    'END:VCALENDAR',
    '',
  ].join('\r\n')
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([content], { type: 'text/calendar;charset=utf-8' }))
  link.download = 'nhac-chup-anh.ics'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 60000)
}

function Trend({ visits, selected, onSelect }) {
  if (visits.length < 2) return null
  const rows = [...visits].reverse()
  const max = Math.ceil(Math.max(2, ...rows.map(count)) / 2) * 2
  const W = 480
  const H = 136
  const padX = 42
  const padTop = 18
  const padBottom = 112
  const spanX = W - padX * 2
  const spanY = padBottom - padTop

  const dots = rows.map((v, i) => [
    padX + (spanX * i) / (rows.length - 1),
    padBottom - (spanY * count(v)) / max,
  ])

  const tickIndices =
    rows.length === 2
      ? [0, 1]
      : rows.length === 3
        ? [0, 1, 2]
        : [0, Math.floor((rows.length - 1) / 2), rows.length - 1]

  return (
    <div className="vh-chart">
      <div className="vh-between">
        <h3>Số tổn thương qua từng lần chụp</h3>
        <small>Chạm vào điểm để xem lần chụp</small>
      </div>
      <div className="vh-chart-stage">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={'Số tổn thương từ lần đầu đến lần cuối ' + rows.map(count).join(', ')}
        >
          <defs>
            <linearGradient id="vh-gradient" x2="0" y2="1">
              <stop stopColor="#8dc8a5" stopOpacity=".45" />
              <stop offset="1" stopColor="#8dc8a5" stopOpacity=".04" />
            </linearGradient>
          </defs>
          <path
            d={`M${padX} ${padTop}h${spanX}M${padX} ${padTop + spanY / 2}h${spanX}M${padX} ${padBottom}h${spanX}`}
            stroke="#d2ddd5"
            strokeDasharray="3 5"
          />
          <text x={padX - 6} y={padTop + 4} textAnchor="end" className="vh-axis-lbl">
            {max}
          </text>
          <text x={padX - 6} y={padBottom + 4} textAnchor="end" className="vh-axis-lbl">
            0
          </text>
          <polygon
            points={`${padX},${padBottom} ` + dots.join(' ') + ` ${W - padX},${padBottom}`}
            fill="url(#vh-gradient)"
          />
          <polyline points={dots.join(' ')} stroke="#17624d" strokeWidth="2.4" fill="none" />
          {dots.map(([x, y], i) => (
            <circle
              key={rows[i].id}
              cx={x}
              cy={y}
              r={rows[i] === selected ? 6 : 4}
              fill={rows[i] === selected ? '#17624d' : '#ffffff'}
              stroke="#17624d"
              strokeWidth="2.2"
            >
              <title>
                {when(rows[i])} · {count(rows[i])} tổn thương
              </title>
            </circle>
          ))}
          {tickIndices.map((idx) => (
            <text
              key={idx}
              x={dots[idx][0]}
              y={H - 4}
              textAnchor={idx === 0 ? 'start' : idx === rows.length - 1 ? 'end' : 'middle'}
              className="vh-axis-lbl"
            >
              {shortDay(rows[idx])}
            </text>
          ))}
        </svg>
        {onSelect &&
          dots.map(([x, y], i) => {
            const row = rows[i]
            return (
              <button
                key={row.id}
                type="button"
                className="vh-chart-hit"
                style={{ left: `${(x / W) * 100}%`, top: `${(y / H) * 100}%` }}
                aria-label={`Chọn lần chụp ngày ${shortDay(row)}: ${count(row)} tổn thương`}
                aria-pressed={row === selected}
                onClick={() => onSelect(row.id)}
              />
            )
          })}
      </div>
      <div className="vh-between">
        <small className="tabular-nums">
          Lần đầu ({shortDay(rows[0])}) · {count(rows[0])} tổn thương
        </small>
        <small className="tabular-nums">
          Gần nhất ({shortDay(rows.at(-1))}) · {count(rows.at(-1))} tổn thương
        </small>
      </div>
    </div>
  )
}

function formatChangeSummary(start, end) {
  if (start == null || end == null) return null
  const diff = end - start
  if (start === 0) {
    if (end === 0) return { diff, pctLabel: '0%', tone: 'flat' }
    return { diff, pctLabel: `+${end} nốt`, tone: 'up' }
  }
  const pct = Math.round((diff / start) * 100)
  return {
    diff,
    pctLabel: `${pct > 0 ? '+' : ''}${pct}%`,
    tone: diff < 0 ? 'down' : diff > 0 ? 'up' : 'flat',
  }
}

export function Result({ data, baseCount, newCount, daysBetween, treatmentWeek }) {
  const changes = [
    ['Mới', data.new],
    ['Còn lại', data.persisted],
    ['Đã lặn', data.healed],
  ]

  const tone = data.inconclusive ? 'inconclusive' : data.status || 'none'
  const statusText = data.inconclusive
    ? 'Chưa đủ thời gian đánh giá'
    : statuses[data.status] || 'Chưa thể đánh giá'

  const regionEntries = Object.entries(data.by_region || {})
  const topShifts = regionEntries
    .filter(([, v]) => v && v.delta !== 0)
    .sort((a, b) => Math.abs(b[1].delta) - Math.abs(a[1].delta))
    .slice(0, 2)

  const comparable = tone !== 'none'
  const startTotal = comparable ? (data.base_count ?? baseCount) : null
  const endTotal = comparable ? (data.new_count ?? newCount) : null
  const deltaSummary = formatChangeSummary(startTotal, endTotal)

  return (
    <div className="vh-result-block">
      {!!data.warnings?.length && <p className="vh-note">{data.warnings.join(' · ')}</p>}

      <div className="vh-golden" aria-label="3 chỉ số so sánh chính">
        <div className={`vh-golden-card vh-tone-${tone}`}>
          <span className="vh-golden-label">Trạng thái theo dõi</span>
          <h3 className="vh-status">{statusText}</h3>
          <div className="vh-golden-meta tabular-nums">
            {daysBetween != null && (
              <span>{daysBetween === 0 ? 'Cùng ngày' : `Cách nhau ${daysBetween} ngày`}</span>
            )}
            {treatmentWeek != null && <span>Tuần {treatmentWeek}/12 điều trị</span>}
          </div>
        </div>

        {deltaSummary && (
          <div className="vh-golden-card">
            <span className="vh-golden-label">Tổng thay đổi tổn thương</span>
            <div className="vh-delta-row tabular-nums">
              <strong>
                {startTotal} → {endTotal}
              </strong>
              <span className={`vh-delta-pill is-${deltaSummary.tone}`}>
                {deltaSummary.pctLabel}
              </span>
            </div>
            <small>
              {deltaSummary.diff < 0
                ? `Giảm ${Math.abs(deltaSummary.diff)} tổn thương`
                : deltaSummary.diff > 0
                  ? `Tăng ${deltaSummary.diff} tổn thương`
                  : 'Số tổn thương giữ nguyên'}
            </small>
          </div>
        )}

        {regionEntries.length > 0 && (
          <div className="vh-golden-card">
            <span className="vh-golden-label">Vùng biến động nổi bật</span>
            {topShifts.length > 0 ? (
              <div className="vh-shift-list">
                {topShifts.map(([key, v]) => (
                  <span
                    key={key}
                    className={`vh-shift-pill ${v.delta < 0 ? 'is-down' : 'is-up'} tabular-nums`}
                  >
                    {REGION_NAMES[key] || 'Khác'} {v.delta > 0 ? '+' : ''}
                    {v.delta}
                  </span>
                ))}
              </div>
            ) : (
              <strong className="vh-shift-flat">Các vùng giữ nguyên</strong>
            )}
            <small>Dựa trên các góc chụp chung giữa hai lần.</small>
          </div>
        )}
      </div>

      {!!data.reasons?.length && <p className="vh-reasons">{data.reasons.join(' · ')}</p>}

      {regionEntries.length > 0 && (
        <div className="vh-delta-visual">
          <FaceHeatmap mode="delta" byRegion={data.by_region} />
        </div>
      )}

      {data.new != null && (
        <div className="vh-counts">
          {changes.map(([key, n]) => (
            <span key={key}>
              <b className="tabular-nums">{n}</b>
              {key}
            </span>
          ))}
        </div>
      )}

      <details className="vh-regions" hidden={!regionEntries.length}>
        <summary>Chi tiết theo vùng mặt</summary>
        <table>
          <thead>
            <tr>
              <th>Vùng</th>
              <th>Ban đầu</th>
              <th>Đã chọn</th>
              <th>Thay đổi</th>
            </tr>
          </thead>
          <tbody>
            {regionEntries.map(([r, v]) => (
              <tr key={r}>
                <td>{REGION_NAMES[r] || 'Khác'}</td>
                <td className="tabular-nums">{v.base}</td>
                <td className="tabular-nums">{v.new}</td>
                <td
                  className={`tabular-nums ${v.delta < 0 ? 'vh-num-down' : v.delta > 0 ? 'vh-num-up' : ''}`}
                >
                  {v.delta > 0 ? '+' : ''}
                  {v.delta}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  )
}

function localDate(date) {
  return new Date(+date - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16)
}

function Reminder({ cadence }) {
  const [message, setMessage] = useState('')
  const [savedAt, setSavedAt] = useState(() => readLocal('remindAt'))
  const [intervalDays, setIntervalDays] = useState(() => readLocal('remindDays') || '14')
  const [dateValue, setDateValue] = useState(() => {
    const saved = new Date(savedAt)
    if (saved > new Date()) return localDate(saved)
    const days = Number(readLocal('remindDays'))
    if ([7, 14, 28, 30].includes(days)) {
      const target = new Date()
      target.setDate(target.getDate() + days)
      return localDate(target)
    }
    return localDate(nextReminder(Date.now()))
  })

  function applyDays(days, note) {
    const target = new Date()
    target.setDate(target.getDate() + days)
    setIntervalDays(String(days))
    setDateValue(localDate(target))
    setMessage(
      writeLocal('remindDays', String(days))
        ? note || `Đã đặt gợi ý nhắc chụp sau ${days} ngày.`
        : 'Trình duyệt không lưu được lựa chọn.',
    )
  }

  function saveTime(value) {
    if (!writeLocal('remindAt', value))
      return setMessage('Trình duyệt không cập nhật được lời nhắc.')
    setSavedAt(value)
    setMessage(
      value
        ? 'Bạn sẽ thấy lời nhắc khi mở màn hình Chụp ảnh từ thời điểm đã chọn.'
        : 'Đã hủy lời nhắc trong ứng dụng.',
    )
  }

  function submit(e) {
    e.preventDefault()
    const date = new Date(dateValue)
    if (!(date > new Date())) return setMessage('Vui lòng chọn thời điểm trong tương lai.')
    if (e.nativeEvent.submitter?.value === 'download') {
      saveReminder(date)
      setMessage('Mở tệp .ics vừa tải và thêm sự kiện vào lịch trên thiết bị.')
    } else {
      saveTime(date.toISOString())
    }
  }

  return (
    <form className="vh-card vh-calendar" onSubmit={submit}>
      {cadence && (
        <div className="vh-cadence-box">
          <div className="vh-between">
            <div>
              <strong>{cadence.title}</strong>
              <p>{cadence.rationale}</p>
              <small>{cadence.milestoneLabel}</small>
              <small>{cadence.citation}</small>
            </div>
            <button
              type="button"
              className="secondary"
              onClick={() =>
                applyDays(
                  cadence.days,
                  `Đã áp dụng lịch gợi ý ${cadence.days} ngày. Chọn Nhắc trong ứng dụng hoặc Tải lịch nhắc để lưu.`,
                )
              }
            >
              Áp dụng {cadence.days} ngày
            </button>
          </div>
        </div>
      )}
      <label>
        Nhắc sau mỗi lần chụp thật{' '}
        <select
          value={intervalDays}
          onChange={(e) =>
            applyDays(Number(e.target.value), 'Đã cập nhật khoảng cách nhắc cho các lần chụp sau.')
          }
        >
          {[7, 14, 28, 30].map((n) => (
            <option key={n} value={n}>
              {n} ngày
            </option>
          ))}
        </select>
      </label>
      <label>
        Ngày giờ chụp tiếp theo{' '}
        <input
          type="datetime-local"
          name="date"
          required
          value={dateValue}
          onChange={(e) => {
            setDateValue(e.target.value)
            setMessage('')
          }}
        />
      </label>
      <button className="primary">Nhắc trong ứng dụng</button>
      <button value="download" className="secondary">
        Tải lịch nhắc
      </button>
      {savedAt && (
        <button type="button" className="vh-link" onClick={() => saveTime(null)}>
          Hủy lời nhắc trong ứng dụng
        </button>
      )}
      <small role="status">
        {message ||
          'Lưu lời nhắc trên trình duyệt hoặc tải tệp .ics để thêm vào lịch trên thiết bị.'}
      </small>
    </form>
  )
}

function Photo({ visit, label, view }) {
  return (
    <figure>
      <PhotoZoom key={visit.id + view} src={imagePath(visit.id, view)} label={label} />
      <figcaption>
        <b className="tabular-nums">
          {label} · {count(visit)} tổn thương
        </b>
        <small className="tabular-nums">{when(visit)}</small>
      </figcaption>
    </figure>
  )
}

function DeleteButton({ label, description, onDelete }) {
  const dialog = useRef(null)
  const title = useId()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function confirmDelete() {
    setBusy(true)
    setError('')
    try {
      await onDelete()
      dialog.current?.close()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <>
      <button
        type="button"
        className="vh-link vh-delete"
        disabled={busy}
        onClick={() => {
          setError('')
          dialog.current.showModal()
        }}
      >
        <Trash2 size={17} aria-hidden="true" />
        {label}
      </button>
      <dialog
        aria-labelledby={title}
        ref={dialog}
        onCancel={(e) => {
          if (busy) e.preventDefault()
        }}
      >
        <h2 id={title}>{label}?</h2>
        <p>{description} Bạn không thể hoàn tác.</p>
        {error && <p role="alert">{error}</p>}
        <div className="vh-actions">
          <button
            type="button"
            className="secondary"
            disabled={busy}
            onClick={() => dialog.current.close()}
          >
            Hủy
          </button>
          <button type="button" className="primary danger" disabled={busy} onClick={confirmDelete}>
            {busy ? 'Đang xóa…' : 'Xác nhận xóa'}
          </button>
        </div>
      </dialog>
    </>
  )
}

function Treatment({ visit, api, setAll }) {
  const [checked, setChecked] = useState(!!visit.on_treatment)
  const [start, setStart] = useState(visit.treatment_start_date ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)
  const changed =
    checked !== !!visit.on_treatment || (checked && start !== (visit.treatment_start_date ?? ''))
  const latest = localDate(new Date(visit.created_at)).slice(0, 10)
  async function save(e) {
    e.preventDefault()
    if (busy || !changed) return
    const body = { on_treatment: checked, treatment_start_date: checked ? start : null }
    setBusy(true)
    setError('')
    try {
      await api(path(visit) + '/treatment', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      setAll((rows) => rows.map((row) => (row.id === visit.id ? { ...row, ...body } : row)))
      setSaved(true)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <form
      className="treatment"
      onSubmit={save}
      onChange={() => {
        setError('')
        setSaved(false)
      }}
    >
      <label className="vh-treatment">
        <input
          type="checkbox"
          disabled={busy}
          checked={checked}
          onChange={(e) => setChecked(e.target.checked)}
        />
        Đang điều trị vào ngày chụp ảnh này
      </label>
      {checked && (
        <label className="start-date">
          Ngày bắt đầu điều trị
          <input
            type="date"
            required
            disabled={busy}
            max={latest}
            value={start}
            onChange={(e) => setStart(e.target.value)}
          />
        </label>
      )}
      {changed && (
        <button className="secondary" disabled={busy}>
          Lưu thay đổi
        </button>
      )}
      {saved && <small role="status">Đã lưu thông tin điều trị.</small>}
      {error && <p role="alert">{error}</p>}
    </form>
  )
}

function NextStepCard({ visit, comparison, daysBetween, navigate }) {
  const guidance = nextStepGuidance({ visit, comparison, daysBetween })
  const cadence = recommendCadence({ visit, comparison })
  const weeks = cadence.treatmentWeek
  const pct = weeks != null ? Math.min(100, Math.round((weeks / 12) * 100)) : 0

  return (
    <section className={`vh-guidance tone-${guidance.tone}`} aria-label="Bước tiếp theo gợi ý">
      <div className="vh-guidance-head">
        <Sparkles size={18} aria-hidden="true" />
        <h3>Bước tiếp theo gợi ý</h3>
      </div>
      <p className="vh-guidance-lead">{guidance.headline}</p>
      <p className="vh-guidance-body">{guidance.action}</p>

      {visit.on_treatment && (
        <div className="vh-milestone">
          <div className="vh-between">
            <span className="tabular-nums">{cadence.milestoneLabel}</span>
          </div>
          {weeks != null && (
            <div className="vh-milestone-bar" aria-hidden="true">
              <div className="vh-milestone-fill" style={{ width: `${pct}%` }} />
            </div>
          )}
          <div className="vh-milestone-ticks" aria-hidden="true">
            <span>Tuần 2 · Dung nạp</span>
            <span>Tuần 6–8 · Đáp ứng sớm</span>
            <span>Tuần 12 · Đầy đủ</span>
          </div>
        </div>
      )}

      {guidance.prompts.length > 0 && (
        <div className="vh-prompts">
          <small>
            {visit.done
              ? 'Hỏi nhanh trợ lý (tự điền sang màn Trò chuyện):'
              : 'Hỏi nhanh sau khi hoàn tất câu hỏi triệu chứng:'}
          </small>
          <div className="vh-prompt-list">
            {guidance.prompts.map((prompt) => (
              <button
                key={prompt}
                type="button"
                className="vh-prompt-btn"
                onClick={() =>
                  navigate(
                    'chat/' + encodeURIComponent(visit.id) + '?q=' + encodeURIComponent(prompt),
                  )
                }
              >
                <MessageSquareText size={16} aria-hidden="true" />
                <span>{prompt}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}

function Detail({ visits, visit, api, navigate, remove, setAll, onSelectVisit, onComparisonData }) {
  const firstVisit = visits.at(-1)
  const visitIndex = visits.findIndex((v) => v.id === visit.id)
  const prevVisit =
    visitIndex >= 0 && visitIndex < visits.length - 1 ? visits[visitIndex + 1] : null
  const canComparePrev = visits.length >= 3 && Boolean(prevVisit) && prevVisit.id !== firstVisit.id

  const [compareMode, setCompareMode] = useState('first')
  const effectiveMode = canComparePrev ? compareMode : 'first'
  const base = effectiveMode === 'previous' && prevVisit ? prevVisit : firstVisit
  const first = visit.id === firstVisit.id

  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [view, setView] = useState('chinh_dien')

  const views = VIEWS.filter(([key]) => hasView(base, key) && hasView(visit, key))
  const activeView = views.some(([key]) => key === view) ? view : 'chinh_dien'

  useEffect(() => {
    if (first) {
      onComparisonData?.(null)
      return
    }
    const controller = new AbortController()
    const { signal } = controller
    setError('')
    setData(null)
    api('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ base_id: base.id, new_id: visit.id }),
      signal,
    })
      .then((x) => {
        if (!signal.aborted) {
          setData(x)
          onComparisonData?.(x)
        }
      })
      .catch((e) => {
        if (!signal.aborted) {
          setError(e.message)
          onComparisonData?.(null)
        }
      })
    return () => controller.abort()
  }, [
    first,
    base.id,
    visit.id,
    visit.on_treatment,
    visit.treatment_start_date,
    api,
    retry,
    onComparisonData,
  ])

  const loading = !first && !data && !error
  const daysBetween = first
    ? null
    : daysBetweenDates(base.created_at || base.created, visit.created_at || visit.created)
  const weeks = treatmentWeeks(visit)
  const baseLabel = effectiveMode === 'previous' ? 'Lần liền trước' : 'Lần đầu'

  async function erase() {
    await api(path(visit), { method: 'DELETE' })
    remove(visit.id)
  }

  return (
    <section className="vh-card vh-detail">
      <div className="vh-between">
        <h2>
          {first
            ? 'Ảnh mốc'
            : effectiveMode === 'previous'
              ? 'So với lần liền trước'
              : 'So với lần đầu'}
        </h2>
        <button type="button" className="vh-link" disabled={loading} onClick={() => window.print()}>
          <Printer size={17} aria-hidden="true" /> In lần này
        </button>
      </div>

      {canComparePrev && !first && (
        <div className="vh-compare-switch" role="group" aria-label="Chọn mốc so sánh">
          <button
            type="button"
            aria-pressed={effectiveMode === 'first'}
            onClick={() => setCompareMode('first')}
          >
            So với Lần đầu
          </button>
          <button
            type="button"
            aria-pressed={effectiveMode === 'previous'}
            onClick={() => setCompareMode('previous')}
          >
            So với Lần liền trước
          </button>
        </div>
      )}

      <ViewTabs views={views} value={activeView} onChange={setView} />

      {first ? (
        <div className="vh-photos">
          <Photo visit={base} label="Lần đầu" view={activeView} />
        </div>
      ) : (
        <BeforeAfterSlider
          baseSrc={imagePath(base.id, activeView)}
          baseLabel={baseLabel}
          baseCount={count(base)}
          baseTime={when(base)}
          newSrc={imagePath(visit.id, activeView)}
          newLabel="Đã chọn"
          newCount={count(visit)}
          newTime={when(visit)}
          viewKey={`${base.id}-${visit.id}-${activeView}`}
        />
      )}

      <Treatment {...{ visit, api, setAll }} />

      {first ? (
        <p>
          {visits.length > 1
            ? 'Chọn lần chụp sau để so sánh với ảnh này.'
            : 'Chụp lần tiếp theo ở cùng góc mặt và ánh sáng để bắt đầu so sánh.'}
        </p>
      ) : (
        <div>
          {loading && <p role="status">Đang so sánh hai ảnh…</p>}
          {error && (
            <p className="vh-note" role="alert">
              {error}{' '}
              <button type="button" className="vh-link" onClick={() => setRetry((n) => n + 1)}>
                Thử lại
              </button>
            </p>
          )}
          {data && (
            <Result
              data={data}
              baseCount={count(base)}
              newCount={count(visit)}
              daysBetween={daysBetween}
              treatmentWeek={weeks}
            />
          )}
        </div>
      )}

      {!loading && (
        <NextStepCard
          visit={visit}
          comparison={first ? null : data}
          daysBetween={daysBetween}
          navigate={navigate}
        />
      )}

      <div className="vh-between vh-actions">
        <button type="button" className="secondary" onClick={() => navigate('chat/' + visit.id)}>
          {visit.done ? 'Xem kết quả' : 'Tiếp tục trò chuyện'}{' '}
          <ArrowRight size={17} aria-hidden="true" />
        </button>
        <DeleteButton
          label="Xóa lần chụp"
          description={'Ảnh, kết quả và hội thoại lúc ' + when(visit) + ' sẽ bị xóa.'}
          onDelete={erase}
        />
      </div>

      <Trend visits={visits} selected={visit} onSelect={onSelectVisit} />

      <a
        className="secondary"
        href={'/api/report?demo=' + visit.demo}
        target="_blank"
        rel="noreferrer"
      >
        Báo cáo tổng hợp
      </a>
      <small>Kết quả chỉ mang tính tham khảo. Hãy đến khám bác sĩ da liễu để được tư vấn.</small>
    </section>
  )
}

export default function History({ api, navigate }) {
  const [all, setAll] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [demo, setDemo] = useState()
  const [id, setId] = useState()
  const [remind, setRemind] = useState(false)
  const [activeComparison, setActiveComparison] = useState(null)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    setError('')
    api('/api/scans', { signal })
      .then((rows) => {
        if (!signal.aborted) setAll(rows.reverse())
      })
      .catch((e) => {
        if (!signal.aborted) setError(e.message)
      })
    return () => {
      controller.abort()
    }
  }, [api, retry])

  const mode = all?.find((v) => v.demo === demo)?.demo ?? all?.[0]?.demo
  const visits = all?.filter((v) => v.demo === mode) || []
  const visit = visits.find((v) => v.id === id) || visits[0]
  const cadence = visit ? recommendCadence({ visit, comparison: activeComparison }) : null
  const capture = () => navigate('capture')

  function remove(key) {
    setAll((rows) => rows.filter((v) => v.id !== key))
  }

  async function deleteAll() {
    await api('/api/users/me', { method: 'DELETE' })
    writeLocal('remindAt', null)
    writeLocal('remindDays', null)
    setRemind(false)
    setAll([])
    try {
      await api('/api/session', { method: 'POST' })
    } catch {
      setError('Đã xóa dữ liệu. Hãy tải lại trang để mở phiên mới.')
    }
  }

  return (
    <section className="vh-page">
      <div className="vh-between vh-header">
        <h1>Theo dõi làn da</h1>
        <div className="vh-actions">
          <button
            type="button"
            className="secondary"
            onClick={() => setRemind(!remind)}
            aria-expanded={remind}
          >
            <CalendarCheck size={18} aria-hidden="true" /> Nhắc chụp
          </button>
          <button type="button" className="primary" onClick={capture}>
            <Camera size={18} aria-hidden="true" /> Chụp ảnh mới
          </button>
        </div>
      </div>
      {remind && <Reminder cadence={cadence} />}
      {error ? (
        <p role="alert">
          {error}{' '}
          <button type="button" className="secondary" onClick={() => setRetry((n) => n + 1)}>
            Thử lại
          </button>
        </p>
      ) : !all ? (
        <p role="status">Đang tải lịch sử…</p>
      ) : !visit ? (
        <div className="vh-card vh-empty">
          <span>
            <CalendarCheck size={38} aria-hidden="true" />
          </span>
          <h2>Chưa có lần chụp nào</h2>
          <p>
            Chụp ảnh đầu tiên để làm mốc. Từ lần tiếp theo, bạn có thể so sánh từng vùng da và xem
            thay đổi theo thời gian.
          </p>
          <button type="button" className="primary" onClick={capture}>
            <Camera size={18} aria-hidden="true" /> Chụp ảnh đầu tiên
          </button>
        </div>
      ) : (
        <>
          {visits.length !== all.length && (
            <div className="vh-actions vh-filter">
              <button type="button" aria-pressed={!mode} onClick={() => setDemo(false)}>
                Ảnh phân tích
              </button>
              <button type="button" aria-pressed={mode} onClick={() => setDemo(true)}>
                Bản demo
              </button>
            </div>
          )}
          {mode && (
            <p className="vh-note">
              Bản demo · Số liệu minh họa, không phản ánh tình trạng da của bạn.
            </p>
          )}
          <div className="vh-layout">
            <section className="vh-card vh-rail">
              <h2>
                Lịch sử <small className="tabular-nums">{visits.length} lần chụp</small>
              </h2>
              <div className="vh-visits">
                {visits.map((v) => (
                  <button
                    type="button"
                    key={v.id}
                    aria-pressed={visit === v}
                    onClick={() => setId(v.id)}
                  >
                    <img src={path(v) + '/image'} width="52" height="58" loading="lazy" alt="" />
                    <span>
                      <span className="tabular-nums">{when(v)}</span>
                      <small className="tabular-nums">
                        {count(v)} tổn thương ·{' '}
                        {(count(v) > 0 && levels[v.vision.severity]) || 'Chưa phân độ'}
                      </small>
                    </span>
                  </button>
                ))}
              </div>
              <DeleteButton
                label="Xóa toàn bộ dữ liệu"
                description="Toàn bộ ảnh, kết quả, hội thoại và lịch nhắc trong ứng dụng của cả bản demo lẫn bản thật sẽ bị xóa."
                onDelete={deleteAll}
              />
            </section>
            <Detail
              key={visit.id}
              visits={visits}
              visit={visit}
              api={api}
              navigate={navigate}
              remove={remove}
              setAll={setAll}
              onSelectVisit={setId}
              onComparisonData={setActiveComparison}
            />
          </div>
        </>
      )}
    </section>
  )
}
