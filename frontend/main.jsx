import React, { useState, useEffect, useRef, useCallback, lazy, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ScanFace,
  MessagesSquare,
  ChartNoAxesCombined,
  CircleHelp,
  X,
  Info,
  FlaskConical,
} from 'lucide-react'
import '@fontsource-variable/manrope'
import '@fontsource-variable/lora'
import './app.css'
import Capture from './Capture'
import { readLocal, writeLocal } from './local'
const Chat = lazy(() => import('./Chat'))
const History = lazy(() => import('./History'))

async function api(path, options = {}) {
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
    const error = new Error(
      typeof detail === 'string'
        ? detail
        : detail?.issues?.map((i) => i.message).join(' ') ||
            'Không xử lý được yêu cầu. Hãy thử lại.',
    )
    error.status = res.status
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
          <button className="primary" onClick={() => location.reload()}>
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
]
function route() {
  return location.hash.slice(1) || 'capture'
}
function parseRoute(raw) {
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
function Recovery() {
  const [code, setCode] = useState('')
  const [error, setError] = useState('')
  const [busyMode, setBusyMode] = useState('')
  const [opened, setOpened] = useState(false)
  const busy = Boolean(busyMode)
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
              <button disabled={busy} className="secondary">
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
            <button disabled={busy} className="primary">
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

function App() {
  const [where, setWhere] = useState(route)
  const [consumedKey, setConsumedKey] = useState('')
  const [health, setHealth] = useState()
  const help = useRef()
  const [helpOpen, setHelpOpen] = useState(false)
  function showHelp() {
    setHelpOpen(true)
    help.current.showModal()
  }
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
    const change = () => {
      setWhere(route())
      setConsumedKey('')
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    const controller = new AbortController()
    openSession(controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) setHealth(value)
      })
      .catch(() => {
        if (!controller.signal.aborted) setHealth({ error: true })
      })
    return () => {
      controller.abort()
      window.removeEventListener('hashchange', change)
    }
  }, [])
  const props = { api, navigate, demo: health?.demo }
  const mockModules = [
    health?.modules?.m1_m2 === 'gia' && 'Số lượng và mức độ',
    health?.modules?.m3 === 'gia' && 'phân loại',
  ].filter(Boolean)
  const boundaryKey = `${page}/${id || ''}`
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
      <dialog onClose={() => setHelpOpen(false)} ref={help} aria-labelledby="help-title">
        <button
          type="button"
          className="close"
          aria-label="Đóng"
          onClick={() => help.current.close()}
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
        {helpOpen && health && !health.error && <Recovery />}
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
              ) : (
                <Capture {...props} ready={health.ok} reader={health.modules?.reader} />
              )}
            </Suspense>
          </ErrorBoundary>
        )}
      </main>
      <footer>
        <Info size={16} aria-hidden="true" />
        Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ da liễu.
      </footer>
    </>
  )
}
createRoot(document.getElementById('root')).render(<App />)
