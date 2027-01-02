import React, { useState, useEffect, useRef, useCallback, lazy, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ScanFace,
  MessagesSquare,
  ChartNoAxesCombined,
  ShieldCheck,
  CircleHelp,
  X,
  Info,
  FlaskConical,
  Ticket,
  CheckCircle2,
  RotateCcw,
  Building2,
  LayoutDashboard,
} from 'lucide-react'
import '@fontsource-variable/manrope'
import '@fontsource-variable/lora'
import './app.css'
import { readLocal, writeLocal } from './local'

const Capture = lazy(() => import('./Capture'))
const Chat = lazy(() => import('./Chat'))
const History = lazy(() => import('./History'))
const ProductShield = lazy(() => import('./ProductShield'))
const EmbedWidget = lazy(() => import('./EmbedWidget'))
const PartnerDemo = lazy(() => import('./PartnerDemo'))
const PartnerPortal = lazy(() => import('./PartnerPortal'))

const DEMO_SPONSOR_CODES = ['MINHKHANG-DEMO', 'LANHDA-DEMO']

const VALIDATION_FIELD_LABELS = {
  patient_name: 'Họ và tên',
  contact: 'Số điện thoại hoặc Zalo',
  service: 'Dịch vụ',
  slot: 'Khung giờ',
  partner_id: 'Đối tác',
  code: 'Mã tài trợ',
  name: 'Tên sản phẩm',
}

export function formatApiDetail(detail, fallback = 'Không xử lý được yêu cầu. Hãy thử lại.') {
  if (typeof detail === 'string' && detail.trim()) return detail
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (typeof item === 'string') return item.trim()
        if (!item || typeof item !== 'object') return ''
        const msg = String(item.msg || item.message || '').trim()
        if (!msg) return ''
        const loc = Array.isArray(item.loc) ? item.loc.at(-1) : ''
        const label = loc && VALIDATION_FIELD_LABELS[loc] ? `${VALIDATION_FIELD_LABELS[loc]}: ` : ''
        return `${label}${msg}`
      })
      .filter(Boolean)
    if (parts.length > 0) return parts.join(' · ')
  }
  if (detail && typeof detail === 'object') {
    if (detail.message) return detail.message
    if (Array.isArray(detail.issues) && detail.issues.length > 0) {
      const joined = detail.issues
        .map((i) => i?.message)
        .filter(Boolean)
        .join(' ')
      if (joined) return joined
    }
  }
  return fallback
}

export async function api(path, options = {}) {
  let res
  try {
    res = await fetch(path, options)
  } catch {
    throw new Error('Không thể kết nối. Hãy kiểm tra mạng và thử lại.')
  }
  if (res.status === 204) return
  const data = await res.json().catch(() => null)
  if (!res.ok || !data) {
    const detail = data?.detail
    const error = new Error(formatApiDetail(detail))
    error.status = res.status
    if (detail && typeof detail === 'object') error.data = detail
    throw error
  }
  return data
}

async function openSession(signal) {
  const uid = readLocal('uid')
  const options = { method: 'POST', signal }
  const session = uid
    ? api('/api/session', { ...options, headers: { 'X-User': uid } })
        .catch((error) => {
          if (error.status !== 401) throw error
          return api('/api/session', options)
        })
        .then(() => writeLocal('uid', null))
    : api('/api/session', options)
  const [health] = await Promise.all([api('/api/health', { signal }), session])
  return health
}

class ErrorBoundary extends React.Component {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    if (this.state.failed)
      return (
        <section role="alert" className="empty panel">
          <h1>Chưa mở được màn hình này</h1>
          <p>Hãy kiểm tra kết nối rồi tải lại trang.</p>
          <button type="button" className="primary" onClick={() => location.reload()}>
            Tải lại
          </button>
        </section>
      )
    return this.props.children
  }
}

function navigate(page) {
  location.hash = page
}

const pages = [
  ['capture', 'Chụp ảnh', ScanFace],
  ['chat', 'Trò chuyện', MessagesSquare],
  ['history', 'Theo dõi', ChartNoAxesCombined],
  ['shield', 'Soi sản phẩm', ShieldCheck],
]

export function detectAppMode(pathname = '/') {
  const path = String(pathname || '/').toLowerCase()
  if (path.startsWith('/embed')) return 'embed'
  if (path.startsWith('/partner-demo')) return 'partner-demo'
  if (path.startsWith('/partner')) return 'partner'
  return 'b2c'
}

function route() {
  return location.hash.slice(1) || 'capture'
}

export function parseRoute(raw) {
  const [pathPart, queryPart = ''] = (raw || 'capture').split('?')
  const [page, rawId] = pathPart.split('/')
  let id
  if (rawId) {
    try {
      id = decodeURIComponent(rawId)
    } catch {
      id = rawId
    }
  }
  const params = new URLSearchParams(queryPart)
  const prefill = params.get('q') || ''
  return { page: page || 'capture', id, prefill }
}

function focusRecoveryCode(node) {
  node?.focus()
}

function Recovery({ onBusyChange }) {
  const [code, setCode] = useState('')
  const [error, setError] = useState('')
  const [busyMode, setBusyMode] = useState('')
  const [opened, setOpened] = useState(false)
  const busy = Boolean(busyMode)

  useEffect(() => {
    onBusyChange?.(busy)
    return () => onBusyChange?.(false)
  }, [busy, onBusyChange])
  async function submit(event) {
    event.preventDefault()
    if (busy) return
    const restore = event.currentTarget.elements.namedItem('code')
    setBusyMode(restore ? 'restore' : 'create')
    setError('')
    try {
      if (restore) {
        await api('/api/recover', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ code: restore.value.trim() }),
        })
        location.replace(location.pathname + '#history')
        location.reload()
      } else {
        const result = await api('/api/recovery', { method: 'POST' })
        setCode(result.code)
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setBusyMode('')
    }
  }
  return (
    <section className="recovery">
      <button
        type="button"
        className="secondary"
        aria-expanded={opened}
        disabled={busy}
        onClick={() => {
          setOpened(!opened)
          setError('')
          setCode('')
        }}
      >
        Mã khôi phục lịch sử
      </button>
      {opened && (
        <>
          <p>
            Mã dùng một lần trong 90 ngày. Ai có mã có thể xem và xóa lịch sử của bạn. Hãy giữ kín
            mã. Tạo mã mới sẽ hủy mã trước.
          </p>
          {code ? (
            <p role="status">
              Hãy sao chép và lưu mã trước khi đóng cửa sổ này.
              <code
                ref={focusRecoveryCode}
                tabIndex={0}
                translate="no"
                onFocus={(event) => window.getSelection()?.selectAllChildren(event.currentTarget)}
              >
                {code}
              </code>
            </p>
          ) : (
            <form onSubmit={submit}>
              <button type="submit" disabled={busy} className="secondary">
                Tạo mã mới
              </button>
            </form>
          )}
          <p>
            Để mở lại lịch sử, nhập mã trên trình duyệt có lịch sử trống. Phiên cũ sẽ bị đăng xuất.
          </p>
          <form onSubmit={submit}>
            <label>
              Nhập mã khôi phục
              <input
                name="code"
                type="password"
                autoComplete="off"
                spellCheck={false}
                required
                maxLength={64}
              />
            </label>
            <button type="submit" disabled={busy} className="primary">
              Khôi phục lịch sử
            </button>
          </form>
          {busy && (
            <p role="status">
              {busyMode === 'restore' ? 'Đang khôi phục lịch sử…' : 'Đang tạo mã khôi phục…'}
            </p>
          )}
          {error && (
            <p role="alert" className="error">
              {error}
            </p>
          )}
        </>
      )}
    </section>
  )
}

function QuotaModalContent({ quota, onQuotaUpdated, onClose, onOpenShield, onBusyChange }) {
  const [code, setCode] = useState('')
  const [busy, setBusy] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    onBusyChange?.(Boolean(busy))
    return () => onBusyChange?.(false)
  }, [busy, onBusyChange])

  const baseLimit = quota?.base_limit ?? 3
  const limit = quota?.limit ?? baseLimit + (quota?.extra ?? 0)
  const used = quota?.used ?? 0
  const remaining = quota?.remaining ?? Math.max(0, limit - used)
  const pct = limit > 0 ? Math.min(100, Math.round((remaining / limit) * 100)) : 0

  async function redeem(event) {
    event.preventDefault()
    const clean = code.trim()
    if (!clean || busy) return
    setBusy('redeem')
    setError('')
    setMessage('')
    try {
      const res = await api('/api/quota/redeem', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: clean }),
      })
      if (res?.quota) onQuotaUpdated(res.quota)
      setMessage(res?.message || `Đã kích hoạt mã ${clean} thành công.`)
      setCode('')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy('')
    }
  }

  async function demoReset() {
    if (busy) return
    setBusy('reset')
    setError('')
    setMessage('')
    try {
      const res = await api('/api/quota/demo-reset', { method: 'POST' })
      if (res?.quota) onQuotaUpdated(res.quota)
      setMessage(res?.message || 'Đã đặt lại lượt phân tích mẫu cho phiên hiện tại.')
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy('')
    }
  }

  return (
    <>
      <div className="quota-meter">
        <div className="quota-meter-row">
          <span className="quota-meter-label">Hạn mức tuần này (tài khoản cá nhân)</span>
          <strong className="quota-meter-num tabular-nums">
            Còn {remaining}/{limit} lượt
          </strong>
        </div>
        <div
          className="quota-meter-bar"
          role="progressbar"
          aria-label="Lượt phân tích ảnh AI còn lại"
          aria-valuemin={0}
          aria-valuemax={Math.max(1, limit)}
          aria-valuenow={remaining}
        >
          <div
            className={`quota-meter-fill${remaining === 0 ? ' is-empty' : ''}`}
            style={{ width: `${pct}%` }}
          />
        </div>
        <small className="quota-meter-sub">
          Đã dùng {used} lượt trong {quota?.window_days ?? 7} ngày gần nhất.
        </small>
      </div>

      <ul className="quota-tier-list">
        <li>
          <CheckCircle2 size={17} aria-hidden="true" />
          <span>
            <b>{baseLimit} lượt phân tích ảnh da AI miễn phí/tuần</b> tại mục Chụp ảnh (được cộng
            thêm khi nhập mã đối tác tài trợ).
          </span>
        </li>
        <li>
          <CheckCircle2 size={17} aria-hidden="true" />
          <span>
            <b>Miễn phí không giới hạn:</b> Soi sản phẩm &amp; Lá chắn chống Kem Trộn, trò chuyện
            trên lần chụp đã lưu, xem theo dõi tiến triển và xuất báo cáo PDF.
          </span>
        </li>
      </ul>

      <div className="quota-redeem-box">
        <h3>Nhập mã đối tác tài trợ (Demo)</h3>
        <form className="quota-redeem-form" onSubmit={redeem}>
          <input
            type="text"
            name="sponsor_code"
            autoComplete="off"
            spellCheck={false}
            aria-label="Mã đối tác tài trợ"
            placeholder="Nhập mã, ví dụ: MINHKHANG-DEMO…"
            value={code}
            disabled={Boolean(busy)}
            maxLength={40}
            onChange={(e) => setCode(e.target.value.toUpperCase())}
          />
          <button type="submit" className="primary" disabled={Boolean(busy) || !code.trim()}>
            {busy === 'redeem' ? 'Đang áp dụng…' : 'Mở khóa lượt'}
          </button>
        </form>
        <div className="quota-chips">
          <span>Điền nhanh mã mẫu:</span>
          {DEMO_SPONSOR_CODES.map((sampleCode) => (
            <button
              key={sampleCode}
              type="button"
              className="quota-chip"
              translate="no"
              disabled={Boolean(busy)}
              onClick={() => {
                setCode(sampleCode)
                setError('')
              }}
            >
              {sampleCode}
            </button>
          ))}
        </div>
        {message && (
          <p className="quota-ok" role="status">
            {message}
          </p>
        )}
        {error && (
          <p className="error quota-error" role="alert">
            {error}
          </p>
        )}
      </div>

      <div className="quota-dialog-actions">
        <button
          type="button"
          className="secondary"
          disabled={Boolean(busy)}
          onClick={() => {
            onClose()
            onOpenShield()
          }}
        >
          <ShieldCheck size={17} aria-hidden="true" />
          Dùng Soi sản phẩm miễn phí
        </button>

        {quota?.demo_controls && (
          <button type="button" className="secondary" disabled={Boolean(busy)} onClick={demoReset}>
            <RotateCcw size={16} aria-hidden="true" />
            {busy === 'reset' ? 'Đang đặt lại…' : 'Đặt lại lượt mẫu (Demo)'}
          </button>
        )}
      </div>
    </>
  )
}

function App() {
  const [where, setWhere] = useState(route)
  const [consumedKey, setConsumedKey] = useState('')
  const [health, setHealth] = useState()
  const [quota, setQuota] = useState(null)
  const [latestScanId, setLatestScanId] = useState(null)
  const help = useRef()
  const quotaDialog = useRef()
  const syncedRouteRef = useRef(null)
  const [helpOpen, setHelpOpen] = useState(false)
  const [helpBusy, setHelpBusy] = useState(false)
  const [quotaOpen, setQuotaOpen] = useState(false)
  const [quotaBusy, setQuotaBusy] = useState(false)

  function showHelp() {
    setHelpOpen(true)
  }

  const closeHelp = useCallback(() => {
    if (helpBusy) return
    help.current?.close()
  }, [helpBusy])

  const openQuotaModal = useCallback(() => {
    setQuotaOpen(true)
  }, [])

  const closeQuotaModal = useCallback(() => {
    if (quotaBusy) return
    quotaDialog.current?.close()
  }, [quotaBusy])

  useEffect(() => {
    const el = help.current
    if (helpOpen && el && !el.open && typeof el.showModal === 'function') {
      el.showModal()
    }
  }, [helpOpen])

  useEffect(() => {
    const el = quotaDialog.current
    if (quotaOpen && el && !el.open && typeof el.showModal === 'function') {
      el.showModal()
    }
  }, [quotaOpen])

  const refreshQuota = useCallback(async (signal) => {
    try {
      const q = await api('/api/quota', { signal })
      if (!signal?.aborted && q) setQuota(q)
    } catch {
      // Ignore transient quota refresh failure.
    }
  }, [])

  const refreshLatestScan = useCallback(async (signal) => {
    try {
      const list = await api('/api/scans', { signal })
      if (!signal?.aborted && Array.isArray(list)) {
        setLatestScanId(list.length > 0 ? list.at(-1).id : null)
      }
    } catch {
      // Ignore transient scan list failure.
    }
  }, [])

  const handleQuotaChange = useCallback(() => {
    refreshQuota()
    refreshLatestScan()
  }, [refreshQuota, refreshLatestScan])

  const { page, id, prefill: rawPrefill } = parseRoute(where)
  const prefill = rawPrefill && consumedKey !== where ? rawPrefill : ''
  const onPrefillConsumed = useCallback(() => {
    setConsumedKey(where)
    const cleanHash = '#chat' + (id ? '/' + encodeURIComponent(id) : '')
    if (location.hash !== cleanHash) {
      history.replaceState(null, '', location.pathname + location.search + cleanHash)
    }
  }, [where, id])

  useEffect(() => {
    if (parseRoute(route()).page === 'capture') {
      import('./Capture').catch(() => {})
    }
    const change = () => {
      setWhere(route())
      setConsumedKey('')
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    const controller = new AbortController()
    openSession(controller.signal)
      .then((value) => {
        if (controller.signal.aborted) return
        setHealth(value)
        Promise.allSettled([refreshQuota(controller.signal), refreshLatestScan(controller.signal)])
      })
      .catch(() => {
        if (!controller.signal.aborted) setHealth({ error: true })
      })
    return () => {
      controller.abort()
      window.removeEventListener('hashchange', change)
    }
  }, [refreshQuota, refreshLatestScan])

  useEffect(() => {
    if (!health || health.error) return
    const routeKey = `${page}/${id || ''}`
    if (syncedRouteRef.current === null) {
      syncedRouteRef.current = routeKey
      if (page === 'chat' && id) setLatestScanId(id)
      return
    }
    if (syncedRouteRef.current === routeKey) return
    syncedRouteRef.current = routeKey
    if (page === 'chat' && id) {
      setLatestScanId(id)
      return
    }
    const controller = new AbortController()
    if (page === 'shield') {
      refreshLatestScan(controller.signal)
    } else if (page === 'capture') {
      refreshQuota(controller.signal)
    }
    return () => controller.abort()
  }, [page, id, health, refreshLatestScan, refreshQuota])

  const props = { api, navigate, demo: health?.demo }
  const mockModules = [
    health?.modules?.m1_m2 === 'gia' && 'Số lượng và mức độ',
    health?.modules?.m3 === 'gia' && 'phân loại',
  ].filter(Boolean)
  const boundaryKey = `${page}/${id || ''}`

  const quotaLimit = quota?.limit ?? (quota?.base_limit ?? 3) + (quota?.extra ?? 0)
  const quotaRemaining = quota?.remaining
  const hasQuota = quota != null && typeof quotaRemaining === 'number'
  const activeScanId = id || latestScanId

  return (
    <>
      <a
        className="skip-link"
        href="#main-content"
        onClick={(e) => {
          e.preventDefault()
          const target = document.getElementById('main-content')
          target?.focus()
          target?.scrollIntoView({ block: 'start' })
        }}
      >
        Chuyển tới nội dung chính
      </a>
      <header className="top">
        <div>
          <a className="brand" href="#capture">
            <img src="/mark.svg" width="38" height="38" alt="" />
            <span translate="no">AcneTrack</span>
          </a>
          <nav aria-label="Điều hướng chính">
            {pages.map(([key, label, Icon]) => (
              <a href={'#' + key} key={key} aria-current={page === key ? 'page' : undefined}>
                <Icon size={19} aria-hidden="true" />
                {label}
              </a>
            ))}
          </nav>
          <div className="tools">
            {hasQuota && (
              <button
                type="button"
                className={`quota-pill${quotaRemaining === 0 ? ' is-empty' : quotaRemaining === 1 ? ' is-low' : ''}`}
                aria-label={`Còn ${quotaRemaining}/${quotaLimit} lượt phân tích ảnh trong tuần. Bấm để xem chi tiết hoặc nhập mã tài trợ`}
                onClick={openQuotaModal}
              >
                <Ticket size={14} aria-hidden="true" />
                <span className="quota-pill-full tabular-nums">
                  Còn {quotaRemaining}/{quotaLimit} lượt/tuần
                </span>
                <span className="quota-pill-short tabular-nums">
                  {quotaRemaining}/{quotaLimit} lượt
                </span>
              </button>
            )}
            {health?.demo && (
              <button type="button" className="demo" onClick={showHelp}>
                <FlaskConical size={15} aria-hidden="true" />
                Bản demo
              </button>
            )}
            <button type="button" className="help" aria-label="Trợ giúp" onClick={showHelp}>
              <CircleHelp size={22} aria-hidden="true" />
            </button>
          </div>
        </div>
      </header>

      <div className="eco-strip">
        <div className="eco-strip-inner">
          <span className="eco-strip-label">Trải nghiệm hệ sinh thái đối tác minh họa (Demo):</span>
          <div className="eco-strip-links">
            <a className="eco-link" href="/partner-demo">
              <Building2 size={14} aria-hidden="true" />
              Website đối tác mẫu
            </a>
            <a className="eco-link" href="/partner">
              <LayoutDashboard size={14} aria-hidden="true" />
              Cổng Đối tác B2B
            </a>
          </div>
        </div>
      </div>

      <dialog
        onClose={() => {
          setHelpOpen(false)
          setHelpBusy(false)
        }}
        onCancel={(e) => {
          if (helpBusy) e.preventDefault()
        }}
        onClick={(e) => {
          if (e.target === help.current && !helpBusy) closeHelp()
        }}
        ref={help}
        aria-labelledby="help-title"
      >
        <button
          type="button"
          className="close"
          aria-label="Đóng"
          disabled={helpBusy}
          onClick={closeHelp}
        >
          <X aria-hidden="true" />
        </button>
        <h2 id="help-title">Về AcneTrack</h2>
        {health?.demo && (
          <p>
            <b>Bản demo</b> kiểm tra chất lượng ảnh thật.{' '}
            {mockModules.join(' và ') || 'Phần phân tích'} dùng dữ liệu mẫu. Kết quả, hội thoại và
            diễn tiến chỉ để minh họa.
          </p>
        )}
        <p>
          Chụp trực tiếp qua camera có hướng dẫn theo từng góc (Chính diện bắt buộc; có thể thêm Má
          trái và Má phải) hoặc tải cùng lúc 1–3 ảnh từ thiết bị. Hệ thống kiểm tra chất lượng và độ
          đồng nhất khuôn mặt trước khi bạn đồng ý lưu để xem kết quả và trò chuyện.{' '}
          {health?.demo && 'Bạn có thể dùng ảnh mẫu để thử.'}
        </p>
        <p>
          Ảnh và hội thoại được lưu trên máy chủ. Dùng cùng trình duyệt để xem hoặc xóa dữ liệu
          trong mục Theo dõi. Phiên có hạn 90 ngày. Trước khi xóa cookie, hãy tạo mã khôi phục nếu
          muốn xem lại lịch sử. Các lần lưu mới được dọn tự động sau 90 ngày tính từ ngày chụp. Dữ
          liệu từ bản cũ vẫn được giữ đến khi bạn xóa.
        </p>
        <p>
          Camera cần quyền truy cập trên localhost hoặc HTTPS. Bạn cũng có thể tải ảnh từ thiết bị.
        </p>
        {helpOpen && health && !health.error && <Recovery onBusyChange={setHelpBusy} />}
      </dialog>

      <dialog
        ref={quotaDialog}
        className="quota-dialog"
        aria-labelledby="quota-title"
        onClose={() => {
          setQuotaOpen(false)
          setQuotaBusy(false)
        }}
        onCancel={(e) => {
          if (quotaBusy) e.preventDefault()
        }}
        onClick={(e) => {
          if (e.target === quotaDialog.current && !quotaBusy) closeQuotaModal()
        }}
      >
        <button
          type="button"
          className="close"
          aria-label="Đóng"
          disabled={quotaBusy}
          onClick={closeQuotaModal}
        >
          <X aria-hidden="true" />
        </button>
        <h2 id="quota-title">Lượt phân tích AI &amp; Mã đối tác tài trợ</h2>
        {quotaOpen && (
          <QuotaModalContent
            quota={quota}
            onQuotaUpdated={setQuota}
            onClose={closeQuotaModal}
            onOpenShield={() => navigate('shield')}
            onBusyChange={setQuotaBusy}
          />
        )}
      </dialog>

      <main id="main-content" tabIndex={-1}>
        {!health && <p role="status">Đang kết nối…</p>}
        {health?.error && (
          <p role="alert" className="error">
            Không kết nối được máy chủ. Hãy tải lại trang.
          </p>
        )}
        {health?.ok === false && (
          <p role="alert" className="error">
            Mô hình phân tích ảnh chưa sẵn sàng. Bạn vẫn có thể xem lịch sử.
          </p>
        )}
        {health && !health.error && (
          <ErrorBoundary key={boundaryKey}>
            <Suspense fallback={<p role="status">Đang tải…</p>}>
              {page === 'history' ? (
                <History {...props} />
              ) : page === 'chat' ? (
                <Chat
                  {...props}
                  key={id || 'latest'}
                  id={id}
                  reader={health.modules?.reader}
                  prefill={prefill}
                  onPrefillConsumed={onPrefillConsumed}
                />
              ) : page === 'shield' ? (
                <ProductShield
                  api={api}
                  navigate={navigate}
                  latestScanId={activeScanId}
                  demo={health?.demo}
                />
              ) : (
                <Capture
                  {...props}
                  ready={health.ok}
                  reader={health.modules?.reader}
                  quota={quota}
                  onQuotaChange={handleQuotaChange}
                  onOpenQuotaModal={openQuotaModal}
                />
              )}
            </Suspense>
          </ErrorBoundary>
        )}
      </main>
      <footer className="b2c-footer">
        <div className="b2c-footer-note">
          <Info size={16} aria-hidden="true" />
          <span>Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ da liễu.</span>
        </div>
        <div className="b2c-footer-links">
          <a href="/partner-demo">Website đối tác mẫu (Demo)</a>
          <span aria-hidden="true">·</span>
          <a href="/partner">Cổng Đối tác B2B (Demo)</a>
        </div>
      </footer>
    </>
  )
}

const MODE_TITLES = {
  b2c: 'AcneTrack · Theo dõi và chăm sóc da mụn',
  embed: 'Tiện ích tư vấn · AcneTrack',
  'partner-demo': 'Website đối tác mẫu (Demo) · AcneTrack',
  partner: 'Cổng Đối tác B2B (Demo) · AcneTrack',
}

function RootShell() {
  const mode = detectAppMode(typeof window !== 'undefined' ? window.location.pathname : '/')

  useEffect(() => {
    if (typeof document !== 'undefined' && MODE_TITLES[mode]) {
      document.title = MODE_TITLES[mode]
    }
  }, [mode])

  if (mode === 'embed') {
    return (
      <ErrorBoundary>
        <Suspense fallback={<p role="status">Đang tải tiện ích…</p>}>
          <EmbedWidget />
        </Suspense>
      </ErrorBoundary>
    )
  }
  if (mode === 'partner-demo') {
    return (
      <ErrorBoundary>
        <Suspense fallback={<p role="status">Đang tải trang đối tác mẫu…</p>}>
          <PartnerDemo />
        </Suspense>
      </ErrorBoundary>
    )
  }
  if (mode === 'partner') {
    return (
      <ErrorBoundary>
        <Suspense fallback={<p role="status">Đang tải Cổng Đối tác B2B…</p>}>
          <PartnerPortal />
        </Suspense>
      </ErrorBoundary>
    )
  }
  return <App />
}

const rootEl = typeof document !== 'undefined' ? document.getElementById('root') : null
if (rootEl) createRoot(rootEl).render(<RootShell />)
