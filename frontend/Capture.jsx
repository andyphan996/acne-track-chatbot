import React, { useState, useRef, useEffect } from 'react'
import { prepareImage } from './image'
import { nextReminder, readLocal, writeLocal } from './local'
import { VIEWS, ViewTabs } from './views'
import {
  Camera,
  ImageUp,
  SunMedium,
  ScanFace,
  Eye,
  LockKeyhole,
  ArrowRight,
  CircleAlert,
  CircleCheck,
  CircleX,
  RotateCcw,
  FlipHorizontal2,
  Image as Picture,
  LoaderCircle,
} from 'lucide-react'
const tips = [
  [SunMedium, 'Ánh sáng tự nhiên', 'Đứng gần cửa sổ, tránh ánh sáng ngược.'],
  [
    ScanFace,
    'Góc nào cũng được',
    'Chính diện, nghiêng hay chụp gần vùng da đều phân tích được. Nhìn thẳng là tốt nhất để theo dõi.',
  ],
  [Eye, 'Để mặt mộc', 'Vén tóc, tháo kính và tắt bộ lọc làm đẹp.'],
]
const FRONT = 'chinh_dien'
// Muốn thấy má trái thì phải quay đầu sang phải của mình, và ngược lại.
const turn = {
  [FRONT]: tips[1],
  trai: [
    ScanFace,
    'Quay mặt sang bên phải của bạn',
    'Quay khoảng 45 độ để thấy rõ má trái, vẫn để thấy cả hai mắt.',
  ],
  phai: [
    ScanFace,
    'Quay mặt sang bên trái của bạn',
    'Quay khoảng 45 độ để thấy rõ má phải, vẫn để thấy cả hai mắt.',
  ],
}
export default function Capture({ api, navigate, demo, ready }) {
  // Ảnh từng góc: { source: ảnh gốc, file: ảnh gửi đi, report: kết quả kiểm tra, mirror }
  const [shots, setShots] = useState({}),
    [view, setView] = useState(FRONT)
  const { source, file = null, report = null, mirror = false } = shots[view] || {}
  const passed = Object.fromEntries(VIEWS.map(([key]) => [key, !!shots[key]?.report?.ok]))
  const [preview, setPreview] = useState(''),
    [error, setError] = useState('')
  const [busy, setBusy] = useState(''),
    [camera, setCamera] = useState(false)
  const [consent, setConsent] = useState(false)
  const [treatment, setTreatment] = useState(false)
  const [startDate, setStartDate] = useState('')
  const today = new Date(Date.now() - new Date().getTimezoneOffset() * 60000)
    .toISOString()
    .slice(0, 10)
  const [due] = useState(() => Date.parse(readLocal('remindAt')) <= Date.now())
  const input = useRef(),
    video = useRef(),
    task = useRef(0),
    request = useRef()
  useEffect(() => {
    return () => {
      task.current++
      request.current?.abort()
    }
  }, [])
  useEffect(() => {
    setPreview('')
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  useEffect(() => {
    if (!camera) return
    let disposed = false,
      stream
    async function init() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } },
        })
        if (disposed) stream.getTracks().forEach((t) => t.stop())
        else video.current.srcObject = stream
      } catch {
        if (!disposed) {
          setCamera(false)
          setError(
            'Không mở được camera. Hãy cấp quyền trên HTTPS hoặc localhost, hoặc tải ảnh lên.',
          )
        }
      }
    }
    init()
    return () => {
      disposed = true
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [camera])
  function reset() {
    task.current++
    request.current?.abort()
    setShots(({ [view]: _, ...others }) => others)
    setCamera(false)
    setError('')
    setBusy('')
    if (view !== FRONT) return
    setStartDate('')
    setConsent(false)
    setTreatment(false)
  }
  function open(next) {
    if (busy || next === view) return
    task.current++
    setCamera(false)
    setError('')
    setView(next)
  }
  async function select(photo, flip = false) {
    if (!photo || busy) return
    reset()
    const ticket = task.current
    const controller = new AbortController()
    request.current = controller
    setBusy('Đang kiểm tra ảnh…')
    try {
      const upload = await prepareImage(photo, controller.signal, flip)
      if (ticket !== task.current) return
      const shot = { source: photo, file: upload, mirror: flip }
      setShots((all) => ({ ...all, [view]: shot }))
      const data = new FormData()
      data.append('image', upload)
      data.append('view', view)
      const result = await api('/api/quality', {
        method: 'POST',
        body: data,
        signal: controller.signal,
      })
      if (ticket === task.current)
        setShots((all) => ({ ...all, [view]: { ...shot, report: result } }))
    } catch (e) {
      if (ticket === task.current) {
        reset()
        setError(e.message)
      }
    } finally {
      if (ticket === task.current) setBusy('')
    }
  }
  function capture() {
    const v = video.current
    if (!v.videoWidth) return setError('Camera chưa sẵn sàng. Vui lòng thử lại.')
    const canvas = document.createElement('canvas')
    canvas.width = v.videoWidth
    canvas.height = v.videoHeight
    canvas.getContext('2d').drawImage(v, 0, 0)
    const ticket = ++task.current
    canvas.toBlob(
      (blob) => {
        if (ticket !== task.current) return
        if (!blob) return setError('Không chụp được ảnh. Hãy thử lại.')
        select(new File([blob], 'capture.jpg', { type: 'image/jpeg' }))
      },
      'image/jpeg',
      0.96,
    )
  }
  async function sample() {
    const ticket = ++task.current
    try {
      request.current?.abort()
      request.current = new AbortController()
      const r = await fetch(__GUIDE_URL__, { signal: request.current.signal })
      if (!r.ok) throw Error()
      const blob = await r.blob()
      // Some static servers return application/octet-stream for WebP on Windows.
      const format = __GUIDE_URL__.endsWith('.webp') ? 'webp' : 'png'
      if (ticket === task.current)
        await select(new File([blob], 'sample.' + format, { type: 'image/' + format }))
    } catch {
      if (ticket === task.current) setError('Không tải được ảnh mẫu. Hãy thử lại.')
    }
  }
  async function save() {
    if (busy || !consent || !ready || !passed[FRONT]) return
    const ticket = ++task.current
    const controller = new AbortController()
    request.current = controller
    const startRoute = location.hash
    const data = new FormData()
    if (treatment && startDate) data.append('treatment_start_date', startDate)
    data.append('image', shots[FRONT].file)
    if (passed.trai) data.append('image_left', shots.trai.file)
    if (passed.phai) data.append('image_right', shots.phai.file)
    data.append('consent', String(consent))
    data.append('on_treatment', String(treatment))
    const photos = Object.values(passed).filter(Boolean).length
    setBusy(photos > 1 ? `Đang phân tích ${photos} ảnh, sẽ lâu hơn một ảnh…` : 'Đang phân tích…')
    setError('')
    try {
      const visit = await api('/api/scans', {
        method: 'POST',
        body: data,
        signal: controller.signal,
      })
      if (ticket !== task.current || controller.signal.aborted || location.hash !== startRoute)
        return
      if (!visit.demo) writeLocal('remindAt', nextReminder(visit.created_at).toISOString())
      navigate('chat/' + visit.id)
    } catch (e) {
      if (ticket === task.current) setError(e.message)
    } finally {
      if (ticket === task.current) setBusy('')
    }
  }
  return (
    <section className="capture">
      <div className="intro">
        <h1>Phân tích làn da</h1>
        <p>
          Chụp hoặc tải ảnh khuôn mặt ở bất kỳ góc nào để bắt đầu theo dõi tình trạng mụn. Có thể
          thêm ảnh má trái và má phải để thấy đủ hai bên mặt.
        </p>
      </div>
      <ViewTabs views={VIEWS} value={view} onChange={open} disabled={!!busy} done={passed} />
      {due && (
        <p className="notice">
          Đến lúc chụp lại để theo dõi. Hãy chọn cùng góc mặt và ánh sáng như lần trước.
        </p>
      )}
      <div
        className="captureBox"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault()
          select(e.dataTransfer.files[0])
        }}
      >
        <div className={'preview ' + (file ? 'chosen' : '')}>
          {camera ? (
            <video ref={video} autoPlay muted playsInline />
          ) : (
            <img
              className={!file && view !== FRONT ? 'side-guide' : undefined}
              src={file ? preview || undefined : __GUIDE_URL__}
              alt={file ? 'Ảnh vừa chọn' : 'Mẫu chụp chính diện'}
            />
          )}
          {!file && (
            <>
              <div className="guides" aria-hidden="true">
                <i />
                <i />
                <i />
                <i />
              </div>
              <div className="oval" aria-hidden="true" />
              {!camera && demo && !busy && view === FRONT && (
                <button className="sample" onClick={sample}>
                  <Picture size={17} />
                  Dùng ảnh mẫu
                  <ArrowRight size={16} />
                </button>
              )}
            </>
          )}
        </div>
        <div className="setup">
          {report ? (
            <>
              <h2>
                {!report.ok
                  ? 'Cần chụp lại ảnh'
                  : report.issues.length
                    ? 'Ảnh dùng được'
                    : 'Ảnh đạt yêu cầu'}
              </h2>
              <div className="checks">
                {report.checks.map((c) => (
                  <div className={c.ok ? '' : 'bad'} key={c.key}>
                    {!c.ok ? <CircleX /> : c.warn ? <CircleAlert /> : <CircleCheck />}
                    {c.label}
                  </div>
                ))}
              </div>
              {report.issues.map((x) => (
                <p key={x.code} className={x.blocking ? 'error' : 'notice'}>
                  {x.message}
                </p>
              ))}
              {source && (
                <button
                  className="flip-photo"
                  type="button"
                  disabled={!!busy}
                  onClick={() => select(source, !mirror)}
                >
                  <FlipHorizontal2 size={17} />
                  {mirror ? 'Bỏ lật ảnh' : 'Lật ảnh (nếu ảnh selfie bị lật gương)'}
                </button>
              )}
              {report.ok && passed[FRONT] && VIEWS.some(([key]) => !passed[key]) && (
                <p className="notice">
                  Có thể thêm{' '}
                  {VIEWS.filter(([key]) => !passed[key]).map(([key, name], i) => (
                    <React.Fragment key={key}>
                      {i > 0 && ' và '}
                      <button type="button" className="add-view" onClick={() => open(key)}>
                        ảnh {name.toLowerCase()}
                      </button>
                    </React.Fragment>
                  ))}{' '}
                  để đếm mụn ở hai bên mặt đúng hơn.
                </p>
              )}
              {report.ok && !passed[FRONT] && (
                <button className="primary" type="button" onClick={() => open(FRONT)}>
                  Chụp ảnh chính <ArrowRight />
                </button>
              )}
              {report.ok && passed[FRONT] && (
                <>
                  {demo && (
                    <p className="notice">
                      Bản demo dùng dữ liệu minh họa, không đánh giá da của bạn.
                    </p>
                  )}
                  <label className="consent">
                    <input
                      type="checkbox"
                      checked={treatment}
                      disabled={!!busy}
                      onChange={(e) => setTreatment(e.target.checked)}
                    />
                    Tôi đang điều trị mụn.
                  </label>
                  {treatment && (
                    <label className="start-date">
                      Ngày bắt đầu điều trị
                      <input
                        type="date"
                        max={today}
                        value={startDate}
                        disabled={!!busy}
                        onChange={(e) => setStartDate(e.target.value)}
                      />
                    </label>
                  )}
                  <label className="consent">
                    <input
                      type="checkbox"
                      checked={consent}
                      disabled={!!busy}
                      onChange={(e) => setConsent(e.target.checked)}
                    />
                    Tôi đồng ý lưu ảnh và hội thoại trên máy chủ để theo dõi trong 90 ngày. Tôi có
                    thể xóa sớm trong mục Theo dõi. Xóa cookie sẽ làm mất quyền truy cập nếu chưa
                    tạo mã khôi phục trong Trợ giúp.
                  </label>
                  <button
                    className="primary"
                    disabled={
                      !consent ||
                      !!busy ||
                      !ready ||
                      (treatment && (!startDate || startDate > today))
                    }
                    onClick={save}
                  >
                    Lưu và trò chuyện <ArrowRight />
                  </button>
                </>
              )}
              <button className="secondary" disabled={!!busy} onClick={reset}>
                <RotateCcw /> Chọn ảnh khác
              </button>
            </>
          ) : (
            !file &&
            !busy && (
              <>
                <h2>Hướng dẫn chụp ảnh</h2>
                <div className="tips">
                  {[tips[0], turn[view], tips[2]].map(([Icon, title, desc]) => (
                    <div key={title}>
                      <span>
                        <Icon />
                      </span>
                      <div>
                        <b>{title}</b>
                        <p>{desc}</p>
                      </div>
                    </div>
                  ))}
                </div>
                {camera ? (
                  <>
                    <button className="primary" onClick={capture}>
                      <Camera />
                      Chụp ngay
                    </button>
                    <button className="secondary" onClick={reset}>
                      Hủy
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      className="primary"
                      onClick={() => {
                        reset()
                        setCamera(true)
                      }}
                    >
                      <Camera />
                      Mở camera
                    </button>
                    <button className="secondary" onClick={() => input.current.click()}>
                      <ImageUp />
                      Tải ảnh lên
                    </button>
                    <input
                      type="file"
                      hidden
                      ref={input}
                      accept="image/jpeg,image/png,image/webp,.heic,.heif"
                      onChange={(e) => {
                        select(e.target.files[0])
                        e.target.value = ''
                      }}
                    />
                    {view !== FRONT && passed[FRONT] && (
                      <button className="secondary" onClick={() => open(FRONT)}>
                        Bỏ qua ảnh này
                      </button>
                    )}
                    <small>JPG, PNG hoặc WebP. Trình duyệt sẽ thu gọn ảnh lớn trước khi gửi.</small>
                  </>
                )}
              </>
            )
          )}
          {busy && (
            <p role="status" className="busy">
              <LoaderCircle />
              {busy}
            </p>
          )}
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
        </div>
      </div>
      <p className="privacy">
        <LockKeyhole size={16} />
        Ảnh chỉ được lưu khi bạn đồng ý.
      </p>
    </section>
  )
}
