import React, { useEffect, useRef, useState } from 'react'
import {
  Camera,
  Check,
  Ghost,
  LoaderCircle,
  SkipForward,
  Sparkles,
  SwitchCamera,
  X,
} from 'lucide-react'
import { EKYC_FRAME_INTERVAL_MS, EKYC_HOLD_MS, analyzeVideoFrame, loadFaceLandmarker } from './ekyc'
import './ekyc.css'

const STEPS = [
  ['chinh_dien', '1. Chính diện'],
  ['trai', '2. Má trái'],
  ['phai', '3. Má phải'],
]

const DEFAULT_EVAL = {
  prompt: 'Đưa khuôn mặt vào giữa khung bầu dục',
  status: 'guide',
  tone: 'neutral',
  reason: 'init',
  readiness: 0,
  checks: [],
}

export default function EkycCamera({
  view,
  done = {},
  ghostUrl = '',
  busy = '',
  error = '',
  stepNotice = '',
  onCapture,
  onSkip,
  onClose,
}) {
  const [facingMode, setFacingMode] = useState('user')
  const [autoCapture, setAutoCapture] = useState(true)
  const [showGhost, setShowGhost] = useState(true)
  const [ghostFailed, setGhostFailed] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [modelState, setModelState] = useState('loading') // 'loading' | 'ready' | 'fallback'
  const [evaluation, setEvaluation] = useState(DEFAULT_EVAL)
  const [holdProgress, setHoldProgress] = useState(0)

  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const landmarkerRef = useRef(null)
  const analysisCanvasRef = useRef(null)
  const prevNoseRef = useRef(null)
  const stableSinceRef = useRef(0)
  const lastFrameAtRef = useRef(0)
  const lastVideoTsRef = useRef(0)
  const snappingRef = useRef(false)
  const onCaptureRef = useRef(onCapture)
  onCaptureRef.current = onCapture

  const mirrored = facingMode === 'user'

  useEffect(() => {
    setGhostFailed(false)
  }, [ghostUrl])

  // Tải lazy MediaPipe FaceLandmarker từ WASM + model tự host nội bộ.
  useEffect(() => {
    let active = true
    loadFaceLandmarker().then((instance) => {
      if (!active) return
      landmarkerRef.current = instance
      setModelState(instance ? 'ready' : 'fallback')
    })
    return () => {
      active = false
    }
  }, [])

  // Mở camera và luôn dọn sạch MediaStream khi đổi camera hoặc đóng giao diện.
  useEffect(() => {
    let disposed = false
    let localStream = null
    setCameraError('')
    prevNoseRef.current = null
    stableSinceRef.current = 0
    setHoldProgress(0)

    function stopTracks(stream) {
      stream?.getTracks().forEach((track) => track.stop())
    }

    async function startStream() {
      if (!navigator.mediaDevices?.getUserMedia) {
        if (!disposed) {
          setCameraError(
            'Trình duyệt không hỗ trợ mở camera. Hãy dùng HTTPS/localhost hoặc tải ảnh lên.',
          )
        }
        return
      }
      try {
        try {
          localStream = await navigator.mediaDevices.getUserMedia({
            audio: false,
            video: {
              facingMode: { ideal: facingMode },
              width: { ideal: 1280 },
              height: { ideal: 960 },
            },
          })
        } catch (err) {
          if (err?.name === 'OverconstrainedError' || err?.name === 'NotFoundError') {
            localStream = await navigator.mediaDevices.getUserMedia({
              audio: false,
              video: true,
            })
            if (!disposed && facingMode === 'environment') {
              setCameraError(
                'Thiết bị này không có camera sau khả dụng, đang dùng camera mặc định.',
              )
            }
          } else {
            throw err
          }
        }
        if (disposed) {
          stopTracks(localStream)
          return
        }
        streamRef.current = localStream
        if (videoRef.current) {
          videoRef.current.srcObject = localStream
          videoRef.current.play?.().catch(() => {})
        }
      } catch {
        if (!disposed) {
          setCameraError(
            'Không mở được camera. Hãy cấp quyền trên HTTPS hoặc localhost, hoặc tải ảnh lên.',
          )
        }
      }
    }

    startStream()
    const handlePageHide = () => stopTracks(streamRef.current)
    window.addEventListener('pagehide', handlePageHide)

    return () => {
      disposed = true
      window.removeEventListener('pagehide', handlePageHide)
      stopTracks(localStream)
      stopTracks(streamRef.current)
      streamRef.current = null
      if (videoRef.current) videoRef.current.srcObject = null
    }
  }, [facingMode])

  // Đặt lại trạng thái giữ yên mỗi khi chuyển góc, đổi camera hoặc bật/tắt tự động chụp.
  useEffect(() => {
    prevNoseRef.current = null
    stableSinceRef.current = 0
    snappingRef.current = false
    setHoldProgress(0)
    setEvaluation(DEFAULT_EVAL)
  }, [view, facingMode, autoCapture])

  function snap(auto = false) {
    const video = videoRef.current
    if (snappingRef.current || busy) return
    if (!video || !video.videoWidth || !video.videoHeight) {
      if (!auto) setCameraError('Camera chưa sẵn sàng. Vui lòng thử lại.')
      return
    }
    snappingRef.current = true
    stableSinceRef.current = 0
    setHoldProgress(0)

    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) {
      snappingRef.current = false
      setCameraError('Không chụp được ảnh. Hãy thử lại.')
      return
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    canvas.toBlob(
      (blob) => {
        snappingRef.current = false
        if (!blob) {
          setCameraError('Không chụp được ảnh. Hãy thử lại.')
          return
        }
        const file = new File([blob], `ekyc-${view}.jpg`, { type: 'image/jpeg' })
        onCaptureRef.current?.(file, { auto, facingMode, view })
      },
      'image/jpeg',
      0.96,
    )
  }

  // Vòng lặp phân tích khung hình ~6–8 FPS (throttle ~135ms) dùng canvas thu nhỏ 320px.
  useEffect(() => {
    if (busy) {
      stableSinceRef.current = 0
      setHoldProgress(0)
      return
    }
    let rafId = 0
    let active = true
    if (!analysisCanvasRef.current) {
      analysisCanvasRef.current = document.createElement('canvas')
    }

    function tick(now) {
      if (!active) return
      rafId = requestAnimationFrame(tick)
      if (now - lastFrameAtRef.current < EKYC_FRAME_INTERVAL_MS) return
      lastFrameAtRef.current = now

      const video = videoRef.current
      if (!video || video.readyState < 2 || !video.videoWidth || snappingRef.current) return

      const ts = Math.max(Math.round(now), lastVideoTsRef.current + 1)
      lastVideoTsRef.current = ts

      const analyzed = analyzeVideoFrame({
        video,
        canvas: analysisCanvasRef.current,
        landmarker: landmarkerRef.current,
        targetView: view,
        facingMode,
        timestampMs: ts,
        prevNose: prevNoseRef.current,
      })
      if (!analyzed) return
      prevNoseRef.current = analyzed.nose
      setEvaluation(analyzed.evaluation)

      if (autoCapture && analyzed.evaluation.status === 'ready') {
        if (!stableSinceRef.current) stableSinceRef.current = now
        const elapsed = now - stableSinceRef.current
        const progress = Math.min(1, elapsed / EKYC_HOLD_MS)
        setHoldProgress(progress)
        if (elapsed >= EKYC_HOLD_MS) {
          snap(true)
        }
      } else {
        if (stableSinceRef.current) {
          stableSinceRef.current = 0
          setHoldProgress(0)
        }
      }
    }

    rafId = requestAnimationFrame(tick)
    return () => {
      active = false
      cancelAnimationFrame(rafId)
    }
  }, [view, facingMode, autoCapture, busy, modelState])

  const ringState =
    evaluation.status === 'ready' ? 'is-ready' : evaluation.tone === 'warn' ? 'is-warn' : 'is-guide'

  const countdownSeconds =
    holdProgress > 0 && evaluation.status === 'ready'
      ? Math.max(0.1, ((1 - holdProgress) * EKYC_HOLD_MS) / 1000).toFixed(1)
      : ''

  const showGhostLayer = Boolean(ghostUrl && showGhost && !ghostFailed)
  const hasFront = Boolean(done.chinh_dien)

  return (
    <>
      <div className="ekyc-stage-wrap">
        <div className="ekyc-stage">
          <video
            ref={videoRef}
            className={'ekyc-video' + (mirrored ? ' is-mirrored' : '')}
            autoPlay
            muted
            playsInline
          />

          {showGhostLayer && (
            <img
              className={'ekyc-ghost' + (mirrored ? ' is-mirrored' : '')}
              src={ghostUrl}
              alt=""
              aria-hidden="true"
              onError={() => setGhostFailed(true)}
            />
          )}

          <svg
            className={'ekyc-overlay ' + ringState}
            viewBox="0 0 320 400"
            preserveAspectRatio="xMidYMid slice"
            aria-hidden="true"
          >
            <defs>
              <mask id="ekyc-oval-cutout">
                <rect width="320" height="400" fill="#fff" />
                <ellipse cx="160" cy="196" rx="94" ry="126" fill="#000" />
              </mask>
            </defs>
            <rect
              width="320"
              height="400"
              fill="rgba(16, 32, 26, 0.48)"
              mask="url(#ekyc-oval-cutout)"
            />
            <ellipse className="ekyc-ring-base" cx="160" cy="196" rx="94" ry="126" />
            <ellipse
              className="ekyc-ring-progress"
              cx="160"
              cy="196"
              rx="94"
              ry="126"
              transform="rotate(-90 160 196)"
              pathLength="100"
              strokeDasharray="100"
              strokeDashoffset={String(Math.max(0, 100 - holdProgress * 100))}
            />
          </svg>

          <div className="ekyc-hud-top">
            <ol className="ekyc-steps" aria-label="Tiến trình chụp 3 góc">
              {STEPS.map(([key, label]) => {
                const isDone = Boolean(done[key])
                const isActive = key === view
                return (
                  <li
                    key={key}
                    className={
                      'ekyc-step' + (isActive ? ' is-active' : '') + (isDone ? ' is-done' : '')
                    }
                    aria-current={isActive ? 'step' : undefined}
                  >
                    {isDone && <Check size={13} aria-hidden="true" />}
                    <span>{label}</span>
                  </li>
                )
              })}
            </ol>

            <span
              className="ekyc-score-pill"
              aria-label={`Điểm sẵn sàng ${evaluation.readiness} trên 100`}
            >
              {evaluation.readiness}/100
            </span>
          </div>
        </div>

        <div className={'ekyc-prompt-bar ' + ringState} aria-live="polite" role="status">
          <div className="ekyc-prompt-main">
            <strong>{evaluation.prompt}</strong>
            {countdownSeconds && <span className="ekyc-countdown">{countdownSeconds}s</span>}
          </div>
          {modelState === 'loading' && (
            <span className="ekyc-prompt-sub">
              Đang tải trợ lý căn khung… Bạn vẫn có thể bấm Chụp ngay.
            </span>
          )}
          {modelState === 'fallback' && (
            <span className="ekyc-prompt-sub">
              Chế độ căn khung cơ bản — giữ mặt trong khung bầu dục và bấm Chụp ngay.
            </span>
          )}
        </div>
      </div>

      <div className="setup ekyc-controls">
        <h2>Camera hướng dẫn trực tiếp</h2>
        {stepNotice && (
          <p className="ekyc-step-toast" role="status">
            {stepNotice}
          </p>
        )}

        <div className="ekyc-mini-checks" aria-label="Tiêu chí khung hình hiện tại">
          {evaluation.checks.map((item) => (
            <span key={item.key} className={'ekyc-chip' + (item.ok ? ' is-ok' : '')}>
              {item.label}
            </span>
          ))}
        </div>

        <button className="primary" type="button" disabled={!!busy} onClick={() => snap(false)}>
          <Camera aria-hidden="true" />
          Chụp ngay
        </button>

        <div className="ekyc-toggle-grid">
          <button
            className="ekyc-toggle"
            type="button"
            disabled={!!busy}
            onClick={() => setFacingMode((mode) => (mode === 'user' ? 'environment' : 'user'))}
          >
            <SwitchCamera size={18} aria-hidden="true" />
            <span>{facingMode === 'user' ? 'Đổi sang camera sau' : 'Đổi sang camera trước'}</span>
          </button>

          <button
            className="ekyc-toggle"
            type="button"
            aria-pressed={autoCapture}
            disabled={!!busy}
            onClick={() => setAutoCapture((on) => !on)}
          >
            <Sparkles size={18} aria-hidden="true" />
            <span>Tự động chụp: {autoCapture ? 'Bật' : 'Tắt'}</span>
          </button>

          {ghostUrl && !ghostFailed && (
            <button
              className="ekyc-toggle"
              type="button"
              aria-pressed={showGhost}
              disabled={!!busy}
              onClick={() => setShowGhost((on) => !on)}
            >
              <Ghost size={18} aria-hidden="true" />
              <span>Bóng ảnh lần đầu: {showGhost ? 'Hiện' : 'Ẩn'}</span>
            </button>
          )}
        </div>

        <p className="ekyc-camera-tip">
          Camera sau thường nét hơn và ít méo hình hơn camera trước.
        </p>

        {view !== 'chinh_dien' && onSkip && (
          <button className="secondary" type="button" disabled={!!busy} onClick={onSkip}>
            <SkipForward size={18} aria-hidden="true" />
            Bỏ qua góc này
          </button>
        )}

        <button className="secondary" type="button" disabled={!!busy} onClick={onClose}>
          <X size={18} aria-hidden="true" />
          {hasFront ? 'Xong, xem lại ảnh' : 'Hủy'}
        </button>

        {busy && (
          <p role="status" className="busy">
            <LoaderCircle aria-hidden="true" />
            {busy}
          </p>
        )}
        {(cameraError || error) && (
          <p className="error" role="alert">
            {cameraError || error}
          </p>
        )}
      </div>
    </>
  )
}
