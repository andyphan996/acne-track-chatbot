import React, { useState, useRef, useEffect } from 'react'
import { prepareImage } from './image'
import { nextReminder, readLocal, writeLocal } from './local'
import { VIEWS, ViewTabs, hasView, imagePath } from './views'
import { scoreFromQualityReport } from './ekyc'
import EkycCamera from './EkycCamera'
import ContextLayers from './ContextLayers'
import './ekyc.css'
import './shield.css'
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
  Images,
  KeyRound,
  ShieldCheck,
} from 'lucide-react'

const tips = [
  [
    SunMedium,
    'Ánh sáng tự nhiên',
    'Đứng gần cửa sổ, tránh ánh sáng ngược hoặc đèn flash chiếu thẳng.',
  ],
  [
    ScanFace,
    'Chụp 1–3 góc chuẩn hóa',
    'Camera hướng dẫn trực tiếp 3 góc (chính diện, má trái, má phải), hoặc kéo thả 1–3 ảnh cùng lúc.',
  ],
  [Eye, 'Để mặt mộc', 'Vén tóc, tháo kính và tắt bộ lọc làm đẹp.'],
]
const FRONT = 'chinh_dien'
const VIEW_LABELS = Object.fromEntries(VIEWS)
const PLACEHOLDER_ALT = {
  [FRONT]: 'Mẫu chụp chính diện',
  trai: 'Khung gợi ý chụp má trái',
  phai: 'Khung gợi ý chụp má phải',
}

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

function readinessMeta(report) {
  const score = scoreFromQualityReport(report)
  if (!report.ok) return { score, label: 'Cần chụp lại', tone: 'is-bad' }
  if (score >= 80) return { score, label: 'Tốt', tone: 'is-good' }
  return { score, label: 'Dùng được', tone: 'is-warn' }
}

function nextCameraView(currentView, doneMap) {
  if (currentView === FRONT) {
    if (!doneMap.trai) return 'trai'
    if (!doneMap.phai) return 'phai'
    return null
  }
  if (currentView === 'trai') {
    if (!doneMap.phai) return 'phai'
    if (!doneMap[FRONT]) return FRONT
    return null
  }
  return !doneMap[FRONT] ? FRONT : null
}

function unassignedReason(item) {
  if (item.message) return item.message
  if (item.reason) return item.reason
  const issueText = item.report?.issues?.map((i) => i.message).join(' ')
  if (issueText) return issueText
  return 'Không thể tự xếp vào một trong 3 góc chụp. Bạn có thể chọn lẻ cho góc cần bổ sung.'
}

export function shouldShowQuotaPrompt(quota, hit402AtRemaining) {
  const remaining = quota?.remaining ?? quota?.scans_remaining
  const hasQuota = quota != null && typeof remaining === 'number'
  if (hasQuota && remaining <= 0) return true
  if (hit402AtRemaining === null) return false
  if (!hasQuota) return true
  if (hit402AtRemaining === 'unknown') return remaining <= 0
  return remaining <= Number(hit402AtRemaining)
}

export default function Capture({
  api,
  navigate,
  demo,
  ready,
  reader,
  quota = null,
  onQuotaChange,
  onOpenQuotaModal,
}) {
  // Ảnh từng góc: { source: ảnh gốc, file: ảnh gửi đi, report: kết quả kiểm tra, mirror }
  const [shots, setShots] = useState({})
  const [view, setView] = useState(FRONT)
  const { source, file = null, report = null, mirror = false } = shots[view] || {}
  const passed = Object.fromEntries(VIEWS.map(([key]) => [key, !!shots[key]?.report?.ok]))
  const shotCount = Object.keys(shots).length

  const [preview, setPreview] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const [camera, setCamera] = useState(false)
  const [stepNotice, setStepNotice] = useState('')
  const [dragging, setDragging] = useState(false)

  const [identity, setIdentity] = useState(null)
  const [samePersonConfirmed, setSamePersonConfirmed] = useState(false)
  const [batchUnassigned, setBatchUnassigned] = useState([])
  const [baselineScan, setBaselineScan] = useState(null)

  const [consent, setConsent] = useState(false)
  // Sau khi bấm phân tích: máy chủ phân tích ảnh, trong lúc đó hỏi 3 lớp câu hỏi (ContextLayers).
  const [analysing, setAnalysing] = useState(null) // { photos, visit, failed } | null
  const [treatment, setTreatment] = useState(false)
  const [startDate, setStartDate] = useState('')
  const [hit402AtRemaining, setHit402AtRemaining] = useState(null)
  const [isQuotaError, setIsQuotaError] = useState(false)

  const today = new Date(Date.now() - new Date().getTimezoneOffset() * 60000)
    .toISOString()
    .slice(0, 10)
  const [due] = useState(() => Date.parse(readLocal('remindAt')) <= Date.now())

  const input = useRef()
  const task = useRef(0)
  const request = useRef()
  const baselineRequest = useRef()
  const hit402QuotaRef = useRef(null)
  const dragDepth = useRef(0)
  const baselineFetched = useRef(false)

  const identityActive = Boolean(identity) && shotCount >= 2
  const identityStatus = identityActive ? identity.status : ''
  const identityBlocked = identityActive && (identityStatus === 'mismatch' || !!identity.blocking)
  const identityNeedsConfirm =
    identityActive &&
    !identityBlocked &&
    (identityStatus === 'uncertain' || !!identity.needs_confirm)

  const quotaRemaining = quota?.remaining ?? quota?.scans_remaining
  const quotaLimit = quota?.limit ?? quota?.weekly_limit ?? quota?.total_limit ?? 3
  const hasQuota = quota != null && typeof quotaRemaining === 'number'
  const quotaEmpty = hasQuota && quotaRemaining <= 0
  const quotaLow = hasQuota && quotaRemaining <= 1
  const showQuotaPrompt = shouldShowQuotaPrompt(quota, hit402AtRemaining)

  const ghostUrl =
    baselineScan && hasView(baselineScan, view) ? imagePath(baselineScan.id, view) : ''

  useEffect(() => {
    return () => {
      task.current++
      request.current?.abort()
      baselineRequest.current?.abort()
    }
  }, [])

  useEffect(() => {
    if (!hasQuota || quotaRemaining <= 0) return
    if (quota === hit402QuotaRef.current) return
    if (hit402AtRemaining !== null) setHit402AtRemaining(null)
    if (isQuotaError) {
      setIsQuotaError(false)
      setError('')
    }
  }, [quota, hasQuota, quotaRemaining, hit402AtRemaining, isQuotaError])

  useEffect(() => {
    setPreview('')
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function reset() {
    task.current++
    request.current?.abort()
    setShots(({ [view]: _, ...others }) => others)
    setCamera(false)
    setStepNotice('')
    setError('')
    setIsQuotaError(false)
    setBusy('')
    setIdentity(null)
    setSamePersonConfirmed(false)
    setBatchUnassigned([])
    if (view !== FRONT) return
    setStartDate('')
    setConsent(false)
    setTreatment(false)
    setHit402AtRemaining(null)
    hit402QuotaRef.current = null
  }

  function open(next) {
    if (busy || next === view) return
    task.current++
    setCamera(false)
    setStepNotice('')
    setError('')
    setIsQuotaError(false)
    setView(next)
  }

  function openCamera() {
    reset()
    setCamera(true)
    if (baselineFetched.current) return
    baselineFetched.current = true
    baselineRequest.current?.abort()
    const controller = new AbortController()
    baselineRequest.current = controller
    api('/api/scans', { signal: controller.signal })
      .then((list) => {
        if (controller.signal.aborted || !Array.isArray(list)) return
        const sameMode = list.filter((item) => Boolean(item.demo) === Boolean(demo))
        if (sameMode.length > 0) setBaselineScan(sameMode[0])
      })
      .catch(() => {})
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

  async function selectBatch(files) {
    if (!files.length || busy) return
    task.current++
    request.current?.abort()
    const ticket = task.current
    const controller = new AbortController()
    request.current = controller

    setCamera(false)
    setStepNotice('')
    setError('')
    setIdentity(null)
    setSamePersonConfirmed(false)
    setBatchUnassigned([])
    setConsent(false)
    setBusy(`Đang kiểm tra và phân góc ${files.length} ảnh…`)

    try {
      const uploads = await Promise.all(
        files.map((photo) => prepareImage(photo, controller.signal, false)),
      )
      if (ticket !== task.current) return
      const data = new FormData()
      for (const upload of uploads) data.append('images', upload)
      const result = await api('/api/quality/batch', {
        method: 'POST',
        body: data,
        signal: controller.signal,
      })
      if (ticket !== task.current) return

      const nextShots = {}
      for (const [key] of VIEWS) {
        const item = result.views?.[key]
        if (!item) continue
        const idx = typeof item.index === 'number' ? item.index : -1
        if (idx < 0 || idx >= files.length) continue
        nextShots[key] = {
          source: files[idx],
          file: uploads[idx],
          report: item.report,
          mirror: false,
        }
      }

      const unassigned = Array.isArray(result.unassigned)
        ? result.unassigned.map((item, i) => ({
            ...item,
            filename: item.filename || files[item.index]?.name || `Ảnh ${i + 1}`,
          }))
        : []

      setShots(nextShots)
      setIdentity(result.identity || null)
      setSamePersonConfirmed(false)
      setBatchUnassigned(unassigned)

      const firstAssigned = nextShots[FRONT]
        ? FRONT
        : VIEWS.find(([key]) => Boolean(nextShots[key]))?.[0] || FRONT
      setView(firstAssigned)

      if (!Object.keys(nextShots).length && !unassigned.length) {
        setError('Không phân loại được góc chụp từ các ảnh vừa chọn. Hãy thử chọn lại.')
      }
    } catch (e) {
      if (ticket === task.current) {
        setError(e.message)
      }
    } finally {
      if (ticket === task.current) setBusy('')
    }
  }

  function handleFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean)
    if (!files.length || busy) return
    if (files.length === 1) {
      select(files[0], false)
      return
    }
    if (files.length > 3) {
      setError('Chỉ chọn tối đa 3 ảnh cùng lúc (ảnh chính, má trái và má phải).')
      return
    }
    selectBatch(files)
  }

  async function handleCameraCapture(photo, meta) {
    if (!photo || busy) return
    const capturedView = meta?.view || view
    task.current++
    request.current?.abort()
    const ticket = task.current
    const controller = new AbortController()
    request.current = controller

    setError('')
    setStepNotice('')
    setIdentity(null)
    setSamePersonConfirmed(false)
    setBatchUnassigned([])
    setBusy('Đang kiểm tra ảnh…')

    try {
      const upload = await prepareImage(photo, controller.signal, false)
      if (ticket !== task.current) return
      const data = new FormData()
      data.append('image', upload)
      data.append('view', capturedView)
      const result = await api('/api/quality', {
        method: 'POST',
        body: data,
        signal: controller.signal,
      })
      if (ticket !== task.current) return

      const shot = { source: photo, file: upload, report: result, mirror: false }
      setShots((all) => ({ ...all, [capturedView]: shot }))

      if (!result.ok) {
        setView(capturedView)
        setCamera(false)
        return
      }

      const nextDone = { ...passed, [capturedView]: true }
      const upcoming = nextCameraView(capturedView, nextDone)
      if (upcoming) {
        setView(upcoming)
        setStepNotice(
          `Đã lưu ${VIEW_LABELS[capturedView]} ✓ — tiếp tục chụp ${VIEW_LABELS[upcoming].toLowerCase()}.`,
        )
      } else {
        setCamera(false)
        setView(FRONT)
        setStepNotice('')
      }
    } catch (e) {
      if (ticket === task.current) {
        setCamera(false)
        setError(e.message)
      }
    } finally {
      if (ticket === task.current) setBusy('')
    }
  }

  function handleCameraSkip() {
    if (busy) return
    if (view === 'trai' && !passed.phai) {
      setView('phai')
      setStepNotice('Đã bỏ qua Má trái — tiếp tục chụp má phải hoặc bấm Bỏ qua góc này.')
      return
    }
    setCamera(false)
    setStepNotice('')
    if (passed[FRONT]) setView(FRONT)
  }

  function handleCameraClose() {
    if (busy) return
    setCamera(false)
    setStepNotice('')
    if (passed[FRONT] && !shots[view]) setView(FRONT)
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
    if (
      busy ||
      !consent ||
      !ready ||
      !passed[FRONT] ||
      identityBlocked ||
      (identityNeedsConfirm && !samePersonConfirmed)
    )
      return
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
    if (samePersonConfirmed) data.append('same_person_confirmed', 'true')
    const photos = Object.values(passed).filter(Boolean).length
    setBusy(photos > 1 ? `Đang phân tích ${photos} ảnh, sẽ lâu hơn một ảnh…` : 'Đang phân tích…')
    setError('')
    setIsQuotaError(false)
    setHit402AtRemaining(null)
    hit402QuotaRef.current = null
    setAnalysing({ photos, visit: null, failed: '' })
    try {
      const visit = await api('/api/scans', {
        method: 'POST',
        body: data,
        signal: controller.signal,
      })
      if (ticket !== task.current || controller.signal.aborted || location.hash !== startRoute)
        return
      onQuotaChange?.()
      if (!visit.demo) writeLocal('remindAt', nextReminder(visit.created_at).toISOString())
      setAnalysing((a) => a && { ...a, visit })
    } catch (e) {
      if (ticket === task.current) {
        if (e.status === 402) {
          hit402QuotaRef.current = quota
          setHit402AtRemaining(hasQuota ? quotaRemaining : 'unknown')
          setIsQuotaError(true)
          setAnalysing(null)
          onQuotaChange?.()
          onOpenQuotaModal?.()
          setError(
            e.message ||
              'Bạn đã dùng hết lượt phân tích ảnh miễn phí trong tuần này. Hãy nhập mã đối tác (MINHKHANG-DEMO hoặc LANHDA-DEMO) để mở khóa thêm lượt hoặc dùng miễn phí mục Soi sản phẩm.',
          )
        } else {
          setIsQuotaError(false)
          setError(e.message)
          setAnalysing((a) => a && { ...a, failed: e.message })
        }
      }
    } finally {
      if (ticket === task.current) setBusy('')
    }
  }

  if (analysing)
    return (
      <ContextLayers
        api={api}
        navigate={navigate}
        reader={reader}
        {...analysing}
        onBack={() => setAnalysing(null)}
      />
    )
  const scoreInfo = report ? readinessMeta(report) : null

  const quotaBanner =
    hasQuota && !showQuotaPrompt ? (
      <div
        className={`cap-quota-banner${quotaEmpty ? ' is-empty' : quotaLow ? ' is-low' : ''}`}
        role="status"
      >
        <span className="cap-quota-text">
          <ShieldCheck size={17} aria-hidden="true" />
          <span className="tabular-nums">
            Còn <b>{quotaRemaining}</b>/{quotaLimit} lượt phân tích ảnh tuần này · Mục Soi sản phẩm
            luôn miễn phí
          </span>
        </span>
        {onOpenQuotaModal && (quotaLow || quotaEmpty) ? (
          <button type="button" className="cap-quota-btn" onClick={() => onOpenQuotaModal()}>
            <KeyRound size={14} aria-hidden="true" />
            Nhập mã đối tác
          </button>
        ) : null}
      </div>
    ) : null

  const quotaUnlockPrompt = showQuotaPrompt ? (
    <div className="cap-quota-box" role="alert">
      <strong>
        <KeyRound size={17} aria-hidden="true" />
        Đã hết lượt phân tích ảnh miễn phí tuần này
      </strong>
      <p>
        Bạn có thể nhập mã đối tác tài trợ (<b translate="no">MINHKHANG-DEMO</b> hoặc{' '}
        <b translate="no">LANHDA-DEMO</b>) để mở khóa thêm lượt, hoặc dùng miễn phí không giới hạn
        mục Soi sản phẩm.
      </p>
      <div className="cap-quota-actions">
        {onOpenQuotaModal ? (
          <button type="button" className="primary" onClick={() => onOpenQuotaModal()}>
            <KeyRound size={16} aria-hidden="true" />
            Nhập mã đối tác
          </button>
        ) : null}
        {navigate ? (
          <button type="button" className="secondary" onClick={() => navigate('shield')}>
            <ShieldCheck size={16} aria-hidden="true" />
            Mở Soi sản phẩm (Miễn phí)
          </button>
        ) : null}
      </div>
    </div>
  ) : null

  const treatmentMissingDate = treatment && !startDate
  const treatmentFutureDate = treatment && Boolean(startDate) && startDate > today
  const saveDisabled =
    !consent ||
    !!busy ||
    !ready ||
    treatmentMissingDate ||
    treatmentFutureDate ||
    identityBlocked ||
    (identityNeedsConfirm && !samePersonConfirmed)

  return (
    <section className="capture">
      <div className="intro">
        <h1>Phân tích làn da</h1>
        <p>
          Chụp trực tiếp 3 góc với hướng dẫn tự động, hoặc chọn cùng lúc 1–3 ảnh khuôn mặt (chính
          diện, má trái, má phải) để theo dõi tình trạng mụn chính xác hơn.
        </p>
      </div>
      <ViewTabs views={VIEWS} value={view} onChange={open} disabled={!!busy} done={passed} />
      {due && (
        <p className="notice">
          Đến lúc chụp lại để theo dõi. Hãy chọn cùng góc mặt và ánh sáng như lần trước.
        </p>
      )}
      <div
        className={'captureBox' + (dragging ? ' is-dragging' : '')}
        onDragEnter={(e) => {
          if (camera || busy) return
          e.preventDefault()
          dragDepth.current++
          setDragging(true)
        }}
        onDragOver={(e) => {
          if (camera || busy) return
          e.preventDefault()
        }}
        onDragLeave={(e) => {
          if (camera || busy) return
          e.preventDefault()
          dragDepth.current = Math.max(0, dragDepth.current - 1)
          if (dragDepth.current === 0) setDragging(false)
        }}
        onDrop={(e) => {
          e.preventDefault()
          dragDepth.current = 0
          setDragging(false)
          if (camera || busy) return
          handleFiles(e.dataTransfer.files)
        }}
      >
        <input
          type="file"
          multiple
          hidden
          ref={input}
          accept="image/jpeg,image/png,image/webp,.heic,.heif"
          onChange={(e) => {
            handleFiles(e.target.files)
            e.target.value = ''
          }}
        />

        {dragging && !camera && (
          <div className="ekyc-drop-banner" aria-hidden="true">
            <Images size={32} />
            <strong>Thả 1–3 ảnh vào đây để tự phân góc</strong>
            <span>Hệ thống sẽ tự xếp ảnh vào Ảnh chính, Má trái và Má phải.</span>
          </div>
        )}

        {camera ? (
          <EkycCamera
            view={view}
            done={passed}
            ghostUrl={ghostUrl}
            busy={busy}
            error={error}
            stepNotice={stepNotice}
            onCapture={handleCameraCapture}
            onSkip={handleCameraSkip}
            onClose={handleCameraClose}
          />
        ) : (
          <>
            <div className={'preview ' + (file ? 'chosen' : '')}>
              <img
                className={!file && view !== FRONT ? 'side-guide' : undefined}
                src={file ? preview || undefined : __GUIDE_URL__}
                width={640}
                height={480}
                alt={
                  file ? `Ảnh ${VIEW_LABELS[view].toLowerCase()} vừa chọn` : PLACEHOLDER_ALT[view]
                }
              />
              {!file && (
                <>
                  <div className="guides" aria-hidden="true">
                    <i />
                    <i />
                    <i />
                    <i />
                  </div>
                  <div className="oval" aria-hidden="true" />
                  {demo && !busy && view === FRONT && (
                    <button className="sample" type="button" onClick={sample}>
                      <Picture size={17} aria-hidden="true" />
                      Dùng ảnh mẫu
                      <ArrowRight size={16} aria-hidden="true" />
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

                  {scoreInfo && (
                    <div className={'ekyc-readiness ' + scoreInfo.tone}>
                      <div className="ekyc-readiness-head">
                        <span>Điểm chuẩn bị ảnh · {scoreInfo.label}</span>
                        <span className="ekyc-readiness-score">{scoreInfo.score}/100</span>
                      </div>
                      <div
                        className="ekyc-readiness-track"
                        role="progressbar"
                        aria-label="Điểm chuẩn bị ảnh"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={scoreInfo.score}
                      >
                        <div
                          className="ekyc-readiness-fill"
                          style={{ width: `${scoreInfo.score}%` }}
                        />
                      </div>
                    </div>
                  )}

                  <div className="checks">
                    {report.checks.map((c) => (
                      <div className={c.ok ? '' : 'bad'} key={c.key}>
                        {!c.ok ? (
                          <CircleX aria-hidden="true" />
                        ) : c.warn ? (
                          <CircleAlert aria-hidden="true" />
                        ) : (
                          <CircleCheck aria-hidden="true" />
                        )}
                        {c.label}
                      </div>
                    ))}
                  </div>
                  {report.issues.map((x) => (
                    <p key={x.code} className={x.blocking ? 'error' : 'notice'}>
                      {x.message}
                    </p>
                  ))}

                  {batchUnassigned.length > 0 && (
                    <div className="ekyc-unassigned" role="status">
                      <strong>
                        Có {batchUnassigned.length} ảnh chưa tự xếp được vào khung góc:
                      </strong>
                      <ul>
                        {batchUnassigned.map((item, idx) => (
                          <li key={`${item.filename}-${idx}`}>
                            <b>{item.filename}</b>: {unassignedReason(item)}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {identityActive && (
                    <div
                      className={
                        'ekyc-identity ' +
                        (identityBlocked
                          ? 'is-mismatch'
                          : identityNeedsConfirm
                            ? 'is-uncertain'
                            : 'is-match')
                      }
                      role={identityBlocked ? 'alert' : 'status'}
                    >
                      <div className="ekyc-identity-head">
                        {identityBlocked ? (
                          <CircleX size={18} aria-hidden="true" />
                        ) : identityNeedsConfirm ? (
                          <CircleAlert size={18} aria-hidden="true" />
                        ) : (
                          <CircleCheck size={18} aria-hidden="true" />
                        )}
                        <span>
                          {identityBlocked
                            ? 'Khuôn mặt không đồng nhất'
                            : identityNeedsConfirm
                              ? 'Cần xác nhận cùng một khuôn mặt'
                              : 'Cùng một khuôn mặt'}
                        </span>
                      </div>
                      {identity.message && <p>{identity.message}</p>}
                      {identityBlocked && (
                        <p>
                          Hãy chuyển sang góc ảnh chưa khớp và bấm Chọn ảnh khác để đổi ảnh cùng một
                          khuôn mặt trước khi lưu.
                        </p>
                      )}
                      {identityNeedsConfirm && (
                        <label className="ekyc-identity-confirm">
                          <input
                            type="checkbox"
                            checked={samePersonConfirmed}
                            disabled={!!busy}
                            onChange={(e) => setSamePersonConfirmed(e.target.checked)}
                          />
                          <span>Tôi xác nhận các ảnh này đều là cùng một khuôn mặt.</span>
                        </label>
                      )}
                    </div>
                  )}

                  {source && (
                    <button
                      className="flip-photo"
                      type="button"
                      disabled={!!busy}
                      onClick={() => select(source, !mirror)}
                    >
                      <FlipHorizontal2 size={17} aria-hidden="true" />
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
                      Chụp ảnh chính <ArrowRight aria-hidden="true" />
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
                        <>
                          <label className="start-date">
                            Ngày bắt đầu điều trị (bắt buộc)
                            <input
                              type="date"
                              name="treatment_start_date"
                              max={today}
                              value={startDate}
                              disabled={!!busy}
                              aria-invalid={treatmentMissingDate || treatmentFutureDate}
                              onChange={(e) => setStartDate(e.target.value)}
                            />
                          </label>
                          {treatmentMissingDate && (
                            <p className="ekyc-inline-hint" role="status">
                              Hãy chọn ngày bắt đầu điều trị để mở nút Lưu và trò chuyện.
                            </p>
                          )}
                          {treatmentFutureDate && (
                            <p className="error" role="alert">
                              Ngày bắt đầu điều trị phải trùng hoặc trước hôm nay.
                            </p>
                          )}
                        </>
                      )}
                      <label className="consent">
                        <input
                          type="checkbox"
                          checked={consent}
                          disabled={!!busy}
                          onChange={(e) => setConsent(e.target.checked)}
                        />
                        Tôi đồng ý lưu ảnh và hội thoại trên máy chủ để theo dõi trong 90 ngày. Tôi
                        có thể xóa sớm trong mục Theo dõi. Xóa cookie sẽ làm mất quyền truy cập nếu
                        chưa tạo mã khôi phục trong Trợ giúp.
                      </label>
                      {quotaBanner}
                      {quotaUnlockPrompt}
                      <button
                        className="primary"
                        type="button"
                        disabled={saveDisabled}
                        onClick={save}
                      >
                        Lưu và trò chuyện <ArrowRight aria-hidden="true" />
                      </button>
                    </>
                  )}
                  <button className="secondary" type="button" disabled={!!busy} onClick={reset}>
                    <RotateCcw aria-hidden="true" /> Chọn ảnh khác
                  </button>
                </>
              ) : (
                !file &&
                !busy && (
                  <>
                    <h2>Hướng dẫn chụp ảnh</h2>
                    {quotaBanner}
                    {quotaUnlockPrompt}
                    <div className="tips">
                      {[tips[0], turn[view], tips[2]].map(([Icon, title, desc]) => (
                        <div key={title}>
                          <span>
                            <Icon aria-hidden="true" />
                          </span>
                          <div>
                            <b>{title}</b>
                            <p>{desc}</p>
                          </div>
                        </div>
                      ))}
                    </div>
                    {batchUnassigned.length > 0 && (
                      <div className="ekyc-unassigned" role="status">
                        <strong>
                          Có {batchUnassigned.length} ảnh chưa tự xếp được vào khung góc:
                        </strong>
                        <ul>
                          {batchUnassigned.map((item, idx) => (
                            <li key={`${item.filename}-${idx}`}>
                              <b>{item.filename}</b>: {unassignedReason(item)}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    <button className="primary" type="button" onClick={openCamera}>
                      <Camera aria-hidden="true" />
                      Mở camera
                    </button>
                    <button
                      className="secondary"
                      type="button"
                      onClick={() => input.current.click()}
                    >
                      <ImageUp aria-hidden="true" />
                      Tải ảnh lên
                    </button>
                    {view !== FRONT && passed[FRONT] && (
                      <button className="secondary" type="button" onClick={() => open(FRONT)}>
                        Bỏ qua ảnh này
                      </button>
                    )}
                    <small className="ekyc-drop-hint">
                      Chọn hoặc kéo thả 1–3 ảnh (JPG, PNG, WebP) cùng lúc để tự phân góc. Trình
                      duyệt sẽ thu gọn ảnh lớn trước khi gửi.
                    </small>
                  </>
                )
              )}
              {busy && (
                <p role="status" className="busy">
                  <LoaderCircle aria-hidden="true" />
                  {busy}
                </p>
              )}
              {error && (
                <p className="error" role="alert">
                  {error}
                </p>
              )}
            </div>
          </>
        )}
      </div>
      <p className="privacy">
        <LockKeyhole size={16} aria-hidden="true" />
        Ảnh chỉ được lưu khi bạn đồng ý.
      </p>
    </section>
  )
}
