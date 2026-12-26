import React, { useEffect, useState, useRef, useId } from 'react'
import { Camera, CalendarCheck, Printer, Trash2, ArrowRight } from 'lucide-react'
import './history.css'
import PhotoZoom from './PhotoZoom'
import { VIEWS, ViewTabs, hasView, imagePath, total } from './views'
import { nextReminder, readLocal, writeLocal } from './local'

const statuses = {
  cai_thien: 'Cải thiện',
  on_dinh: 'Ổn định',
  xau_di: 'Xấu đi',
  khong_dap_ung: 'Không đáp ứng',
}
const regions = { tran: 'Trán', ma_trai: 'Má trái', ma_phai: 'Má phải', mui: 'Mũi', cam: 'Cằm' }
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

function Trend({ visits, selected }) {
  if (visits.length < 2) return ''
  const rows = [...visits].reverse()
  const max = Math.ceil(Math.max(2, ...rows.map(count)) / 2) * 2
  const dots = rows.map((v, i) => [
    18 + (444 * i) / (rows.length - 1),
    114 - (100 * count(v)) / max,
  ])
  return (
    <div className="vh-chart">
      <h3>Số tổn thương qua từng lần chụp</h3>
      <svg
        viewBox="0 0 480 128"
        role="img"
        aria-label={'Số tổn thương từ lần đầu đến lần cuối ' + rows.map(count).join(', ')}
      >
        <defs>
          <linearGradient id="vh-gradient" x2="0" y2="1">
            <stop stopColor="#8dc8a5" stopOpacity=".5" />
            <stop offset="1" stopColor="#8dc8a5" stopOpacity=".04" />
          </linearGradient>
        </defs>
        <path d="M18 14h444M18 64h444M18 114h444" stroke="#d2ddd5" strokeDasharray="3 5" />
        <polygon points={'18,114 ' + dots.join(' ') + ' 462,114'} fill="url(#vh-gradient)" />
        <polyline points={dots.join(' ')} stroke="#17624d" strokeWidth="2.4" fill="none" />
        {dots.map(([x, y], i) => (
          <circle
            key={i}
            cx={x}
            cy={y}
            r={rows[i] === selected ? 6 : 4}
            fill="#17624d"
            stroke="white"
            strokeWidth="2"
          >
            <title>
              {when(rows[i])} · {count(rows[i])}
            </title>
          </circle>
        ))}
      </svg>
      <div className="vh-between">
        <small>Lần đầu · {count(rows[0])}</small>
        <small>Gần nhất · {count(rows.at(-1))}</small>
      </div>
    </div>
  )
}

export function Result({ data }) {
  const changes = [
    ['Mới', data.new],
    ['Còn lại', data.persisted],
    ['Đã lặn', data.healed],
  ]
  return (
    <>
      {!!data.warnings.length && <p className="vh-note">{data.warnings.join(' · ')}</p>}
      <h3 className="vh-status">
        {data.inconclusive
          ? 'Chưa đủ thời gian đánh giá'
          : statuses[data.status] || 'Chưa thể đánh giá'}
      </h3>
      <p>{data.reasons.join(' · ')}</p>
      {data.new != null && (
        <div className="vh-counts">
          {changes.map(([key, n]) => (
            <span key={key}>
              <b>{n}</b>
              {key}
            </span>
          ))}
        </div>
      )}
      <details className="vh-regions" hidden={!Object.keys(data.by_region).length}>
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
            {Object.entries(data.by_region).map(([r, v]) => (
              <tr key={r}>
                <td>{regions[r] || 'Khác'}</td>
                <td>{v.base}</td>
                <td>{v.new}</td>
                <td>
                  {v.delta > 0 ? '+' : ''}
                  {v.delta}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </>
  )
}

function localDate(date) {
  return new Date(+date - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16)
}
function Reminder() {
  const [message, setMessage] = useState('')
  const [savedAt, setSavedAt] = useState(() => readLocal('remindAt'))
  const [dateValue, setDateValue] = useState(() => {
    const saved = new Date(savedAt)
    return localDate(saved > new Date() ? saved : nextReminder(Date.now()))
  })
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
      <label>
        Nhắc sau mỗi lần chụp thật{' '}
        <select
          defaultValue={readLocal('remindDays') || '14'}
          onChange={(e) => {
            const days = Number(e.target.value)
            const target = new Date()
            target.setDate(target.getDate() + days)
            setDateValue(localDate(target))
            setMessage(
              writeLocal('remindDays', String(days))
                ? 'Đã cập nhật khoảng cách nhắc cho các lần chụp sau.'
                : 'Trình duyệt không lưu được lựa chọn.',
            )
          }}
        >
          {[7, 14, 30].map((n) => (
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
        <b>
          {label} · {count(visit)} tổn thương
        </b>
        <small>{when(visit)}</small>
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
        className="vh-link vh-delete"
        disabled={busy}
        onClick={() => {
          setError('')
          dialog.current.showModal()
        }}
      >
        <Trash2 size={17} />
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
          <button className="secondary" disabled={busy} onClick={() => dialog.current.close()}>
            Hủy
          </button>
          <button className="primary danger" disabled={busy} onClick={confirmDelete}>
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

function Detail({ visits, visit, api, navigate, remove, setAll }) {
  const base = visits.at(-1)
  const first = visit === base
  const [data, setData] = useState()
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [view, setView] = useState('chinh_dien')
  const views = VIEWS.filter(([key]) => hasView(base, key) && hasView(visit, key))
  useEffect(() => {
    if (first) return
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
        if (!signal.aborted) setData(x)
      })
      .catch((e) => {
        if (!signal.aborted) setError(e.message)
      })
    return () => controller.abort()
  }, [first, base.id, visit.id, visit.on_treatment, visit.treatment_start_date, api, retry])
  const loading = !first && !data && !error
  async function erase() {
    await api(path(visit), { method: 'DELETE' })
    remove(visit.id)
  }
  return (
    <section className="vh-card vh-detail">
      <div className="vh-between">
        <h2>{first ? 'Ảnh mốc' : 'So với lần đầu'}</h2>
        <button className="vh-link" disabled={loading} onClick={() => window.print()}>
          <Printer size={17} /> In lần này
        </button>
      </div>
      <ViewTabs views={views} value={view} onChange={setView} />
      <div className="vh-photos">
        <Photo visit={base} label="Lần đầu" view={view} />
        {!first && <Photo visit={visit} label="Đã chọn" view={view} />}
      </div>
      <Treatment {...{ visit, api, setAll }} />
      {first ? (
        <p>
          {visits.length > 1
            ? 'Chọn lần chụp sau để so sánh với ảnh này.'
            : 'Chụp lần tiếp theo ở cùng góc mặt và ánh sáng để bắt đầu so sánh.'}
        </p>
      ) : (
        <>
          <div>
            {loading && <p role="status">Đang so sánh hai ảnh…</p>}
            {error && (
              <p className="vh-note">
                {error}{' '}
                <button className="vh-link" onClick={() => setRetry((n) => n + 1)}>
                  Thử lại
                </button>
              </p>
            )}
            {data && <Result data={data} />}
          </div>
        </>
      )}
      <div className="vh-between vh-actions">
        <button className="secondary" onClick={() => navigate('chat/' + visit.id)}>
          {visit.done ? 'Xem kết quả' : 'Tiếp tục trò chuyện'} <ArrowRight size={17} />
        </button>
        <DeleteButton
          label="Xóa lần chụp"
          description={'Ảnh, kết quả và hội thoại lúc ' + when(visit) + ' sẽ bị xóa.'}
          onDelete={erase}
        />
      </div>
      <Trend visits={visits} selected={visit} />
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
          <button className="secondary" onClick={() => setRemind(!remind)} aria-expanded={remind}>
            <CalendarCheck size={18} /> Nhắc chụp
          </button>
          <button className="primary" onClick={capture}>
            <Camera size={18} /> Chụp ảnh mới
          </button>
        </div>
      </div>
      {remind && <Reminder />}
      {error ? (
        <p role="alert">
          {error}{' '}
          <button className="secondary" onClick={() => setRetry((n) => n + 1)}>
            Thử lại
          </button>
        </p>
      ) : !all ? (
        <p>Đang tải lịch sử…</p>
      ) : !visit ? (
        <div className="vh-card vh-empty">
          <span>
            <CalendarCheck size={38} />
          </span>
          <h2>Chưa có lần chụp nào</h2>
          <p>
            Chụp ảnh đầu tiên để làm mốc. Từ lần tiếp theo, bạn có thể so sánh từng vùng da và xem
            thay đổi theo thời gian.
          </p>
          <button className="primary" onClick={capture}>
            <Camera size={18} /> Chụp ảnh đầu tiên
          </button>
        </div>
      ) : (
        <>
          {visits.length !== all.length && (
            <div className="vh-actions vh-filter">
              <button aria-pressed={!mode} onClick={() => setDemo(false)}>
                Ảnh phân tích
              </button>
              <button aria-pressed={mode} onClick={() => setDemo(true)}>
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
                Lịch sử <small>{visits.length} lần chụp</small>
              </h2>
              <div className="vh-visits">
                {visits.map((v) => (
                  <button key={v.id} aria-pressed={visit === v} onClick={() => setId(v.id)}>
                    <img src={path(v) + '/image'} loading="lazy" alt="" />
                    <span>
                      {when(v)}
                      <small>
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
            <Detail key={visit.id} {...{ visits, visit, api, navigate, remove, setAll }} />
          </div>
        </>
      )}
    </section>
  )
}
