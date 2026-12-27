// Engine phân tích khung hình camera trực tiếp kiểu eKYC (MediaPipe WASM nội bộ + Canvas).
// Chỉ số điểm mốc khớp tracking/landmarks.py và công thức yaw khớp tracking/pose.py.

export const IDX = {
  face_side_r: 234, // má phải của người được chụp
  face_side_l: 454, // má trái của người được chụp
  nose_tip: 1,
  eye_outer_r: 33, // mắt phải của người được chụp
  eye_outer_l: 263, // mắt trái của người được chụp
}

export const EKYC_FRAME_INTERVAL_MS = 135
export const EKYC_HOLD_MS = 1500
export const EKYC_ANALYSIS_MAX_SIDE = 320

export const EKYC_THRESHOLDS = {
  minSideGood: 480,
  minSideWarn: 240,
  darkMean: 70,
  darkBlock: 45,
  brightFrac: 0.25,
  brightBlock: 0.6,
  sharpnessReady: 20,
  sharpnessFallback: 15,
  faceMin: 0.28,
  faceMax: 0.85,
  faceEdgeMax: 0.65,
  centerOffsetMax: 0.22,
  yawFrontalMax: 0.18,
  yawSideMin: 0.25,
  yawSideMax: 0.85,
  yawWrongSide: -0.18,
  rollMax: 12,
  noseShiftMax: 0.025,
}

const WASM_BASE_PATH = '/assets/mediapipe'
const MODEL_ASSET_PATH = '/api/assets/face_landmarker.task'

let landmarkerPromise = null
let landmarkerFailed = false

/**
 * Nạp lazy MediaPipe FaceLandmarker từ WASM và model tự host 100% nội bộ.
 * Nếu trình duyệt hoặc thiết bị không hỗ trợ WASM/model, trả về null để rơi về chế độ Canvas.
 */
export async function loadFaceLandmarker() {
  if (landmarkerFailed) return null
  if (landmarkerPromise) return landmarkerPromise
  landmarkerPromise = (async () => {
    try {
      const { FilesetResolver, FaceLandmarker } = await import('@mediapipe/tasks-vision')
      const fileset = await FilesetResolver.forVisionTasks(WASM_BASE_PATH)
      const instance = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: MODEL_ASSET_PATH,
        },
        runningMode: 'VIDEO',
        numFaces: 1,
      })
      return instance
    } catch {
      landmarkerFailed = true
      landmarkerPromise = null
      return null
    }
  })()
  return landmarkerPromise
}

/**
 * Độ lệch của mũi so với trung điểm hai má theo đúng công thức tracking/pose.py.
 * 0 = nhìn thẳng; âm = thấy rõ má trái (`trai`); dương = thấy rõ má phải (`phai`).
 * Khi ảnh đầu vào bị lật gương ngang (mirrored = true), đảo dấu để quy về người thật.
 */
export function computeYawRatio(landmarks, width = 1, height = 1, mirrored = false) {
  const r = landmarks[IDX.face_side_r]
  const l = landmarks[IDX.face_side_l]
  const nose = landmarks[IDX.nose_tip]
  if (!r || !l || !nose) return 0
  const rx = r.x * width
  const ry = r.y * height
  const lx = l.x * width
  const ly = l.y * height
  const nx = nose.x * width
  const ny = nose.y * height
  const ax = lx - rx
  const ay = ly - ry
  const axisSq = Math.max(ax * ax + ay * ay, 1e-6)
  const raw = ((nx - rx) * ax + (ny - ry) * ay) / axisSq - 0.5
  return mirrored ? -raw : raw
}

/**
 * Độ nghiêng đường nối hai khóe mắt ngoài (độ), khớp backend/quality.py.
 */
export function computeRollDegrees(landmarks, width = 1, height = 1) {
  const eyeR = landmarks[IDX.eye_outer_r]
  const eyeL = landmarks[IDX.eye_outer_l]
  if (!eyeR || !eyeL) return 0
  const dx = (eyeL.x - eyeR.x) * width
  const dy = (eyeL.y - eyeR.y) * height
  let angle = Math.abs((Math.atan2(dy, dx) * 180) / Math.PI)
  if (angle > 90) angle = Math.abs(180 - angle)
  return Number(angle.toFixed(1))
}

/**
 * Đo độ sáng kênh V (HSV), tỉ lệ điểm cháy sáng (V >= 250) và phương sai Laplacian 3x3
 * trên vùng quan tâm (ROI) của ảnh đã vẽ lên canvas thu nhỏ.
 */
export function measureRoiImageMetrics(imageData, roi) {
  const { data, width, height } = imageData
  const x0 = Math.max(0, Math.min(width - 1, Math.floor(roi.x0)))
  const y0 = Math.max(0, Math.min(height - 1, Math.floor(roi.y0)))
  const x1 = Math.max(x0 + 2, Math.min(width - 1, Math.ceil(roi.x1)))
  const y1 = Math.max(y0 + 2, Math.min(height - 1, Math.ceil(roi.y1)))
  const rw = x1 - x0 + 1
  const rh = y1 - y0 + 1
  const total = rw * rh
  if (total < 9) return { brightness: 0, bright_frac: 0, sharpness: 0 }

  const gray = new Float32Array(total)
  let sumV = 0
  let brightCount = 0

  for (let row = 0; row < rh; row++) {
    const sy = y0 + row
    const srcRow = sy * width
    const dstRow = row * rw
    for (let col = 0; col < rw; col++) {
      const idx = (srcRow + x0 + col) * 4
      const r = data[idx]
      const g = data[idx + 1]
      const b = data[idx + 2]
      const v = r >= g ? (r >= b ? r : b) : g >= b ? g : b
      sumV += v
      if (v >= 250) brightCount++
      gray[dstRow + col] = 0.299 * r + 0.587 * g + 0.114 * b
    }
  }

  let lapSum = 0
  let lapSqSum = 0
  let lapCount = 0
  for (let row = 1; row < rh - 1; row++) {
    const base = row * rw
    for (let col = 1; col < rw - 1; col++) {
      const i = base + col
      const lap = gray[i - rw] + gray[i + rw] + gray[i - 1] + gray[i + 1] - 4 * gray[i]
      lapSum += lap
      lapSqSum += lap * lap
      lapCount++
    }
  }
  const meanLap = lapCount ? lapSum / lapCount : 0
  const variance = lapCount ? Math.max(0, lapSqSum / lapCount - meanLap * meanLap) : 0

  return {
    brightness: Number((sumV / total).toFixed(1)),
    bright_frac: Number((brightCount / total).toFixed(3)),
    sharpness: Number(variance.toFixed(1)),
  }
}

/**
 * Kiểm tra góc quay khuôn mặt so với góc mục tiêu (`chinh_dien`, `trai`, `phai`).
 */
export function checkTargetPose(yawRatio, targetView = 'chinh_dien') {
  const t = Number.isFinite(yawRatio) ? yawRatio : 0
  if (targetView === 'chinh_dien') {
    return Math.abs(t) <= EKYC_THRESHOLDS.yawFrontalMax ? 'ok' : 'turned'
  }
  const toward = targetView === 'trai' ? -t : t
  if (toward < EKYC_THRESHOLDS.yawWrongSide) return 'wrong_side'
  if (toward < EKYC_THRESHOLDS.yawSideMin) return 'not_turned'
  if (toward > EKYC_THRESHOLDS.yawSideMax) return 'too_turned'
  return 'ok'
}

/**
 * Tính điểm chuẩn bị ảnh (0..100) theo 5 tiêu chí trọng số:
 * Độ nét (25) + Ánh sáng (25) + Khung hình/Khoảng cách (20) + Góc mặt (20) + Độ phân giải (10).
 */
export function computeReadiness(metrics, targetView = 'chinh_dien') {
  const m = metrics || {}
  const minSide = m.min_side ?? 720
  const brightness = m.brightness ?? 120
  const brightFrac = m.bright_frac ?? 0
  const sharpness = m.sharpness ?? 0

  // 1. Độ phân giải (10đ)
  let resPts = 10
  if (minSide < EKYC_THRESHOLDS.minSideWarn) resPts = 0
  else if (minSide < EKYC_THRESHOLDS.minSideGood) resPts = 5

  // 2. Ánh sáng (25đ)
  let lightPts = 25
  if (brightness < EKYC_THRESHOLDS.darkBlock) lightPts = 0
  else if (brightness < EKYC_THRESHOLDS.darkMean) {
    lightPts = Math.round(
      10 +
        ((brightness - EKYC_THRESHOLDS.darkBlock) /
          (EKYC_THRESHOLDS.darkMean - EKYC_THRESHOLDS.darkBlock)) *
          12,
    )
  }
  if (brightFrac > EKYC_THRESHOLDS.brightBlock) lightPts = 0
  else if (brightFrac > EKYC_THRESHOLDS.brightFrac) {
    const ratio =
      (brightFrac - EKYC_THRESHOLDS.brightFrac) /
      (EKYC_THRESHOLDS.brightBlock - EKYC_THRESHOLDS.brightFrac)
    lightPts = Math.min(lightPts, Math.round(20 * (1 - ratio)))
  }

  // 3. Độ nét (25đ)
  const sharpTarget = m.fallback
    ? EKYC_THRESHOLDS.sharpnessFallback
    : EKYC_THRESHOLDS.sharpnessReady
  let sharpPts = 0
  if (sharpness >= sharpTarget) sharpPts = 25
  else if (sharpness >= 5) sharpPts = Math.round(((sharpness - 5) / (sharpTarget - 5)) * 22)

  // Chế độ dự phòng không có MediaPipe: chuẩn hóa từ ánh sáng + độ nét + độ phân giải
  if (m.fallback) {
    return Math.max(0, Math.min(100, Math.round(((resPts + lightPts + sharpPts) / 60) * 100)))
  }

  if (!m.has_face) {
    return Math.max(0, Math.min(40, Math.round((resPts + lightPts + sharpPts) * 0.5)))
  }

  // 4. Khung hình & khoảng cách (20đ)
  let framePts = 20
  const ratio = m.face_ratio ?? 0
  if (ratio < EKYC_THRESHOLDS.faceMin) {
    framePts = Math.max(4, Math.round((ratio / EKYC_THRESHOLDS.faceMin) * 14))
  } else if (
    ratio > EKYC_THRESHOLDS.faceMax ||
    (m.touches_edge && ratio > EKYC_THRESHOLDS.faceEdgeMax)
  ) {
    framePts = 8
  }
  if ((m.center_offset ?? 0) > EKYC_THRESHOLDS.centerOffsetMax) {
    framePts = Math.min(framePts, 10)
  }

  // 5. Góc mặt & độ nghiêng (20đ)
  let posePts = 20
  const poseState = checkTargetPose(m.yaw_ratio ?? 0, targetView)
  if (poseState === 'wrong_side') posePts = 0
  else if (poseState !== 'ok') posePts = 7
  const roll = Math.abs(m.roll_degrees ?? 0)
  if (roll > EKYC_THRESHOLDS.rollMax) {
    posePts = Math.max(0, posePts - (roll > 18 ? 10 : 5))
  }

  return Math.max(0, Math.min(100, Math.round(resPts + lightPts + sharpPts + framePts + posePts)))
}

/**
 * Ước tính Readiness Score (0..100) cho kết quả trả về từ /api/quality khi server chưa gửi sẵn.
 */
export function scoreFromQualityReport(report) {
  if (!report) return 0
  if (typeof report.readiness_score === 'number' && Number.isFinite(report.readiness_score)) {
    return Math.max(0, Math.min(100, Math.round(report.readiness_score)))
  }
  const m = report.metrics || {}
  const issues = report.issues || []
  const blocking = issues.filter((i) => i.blocking).length
  const warnings = issues.filter((i) => !i.blocking).length
  if (!Object.keys(m).length) return report.ok ? 80 : 15
  let score = 100 - blocking * 35 - warnings * 12
  if (typeof m.sharpness === 'number' && m.sharpness < 15) score -= 8
  if (typeof m.brightness === 'number' && m.brightness < 70) score -= 8
  return Math.max(0, Math.min(100, Math.round(score)))
}

/**
 * Hàm thuần đánh giá 1 khung hình camera trực tiếp theo thứ tự ưu tiên kiểu eKYC ngân hàng.
 * Luôn trả về đúng 1 câu dẫn tiếng Việt ưu tiên cao nhất, trạng thái và điểm sẵn sàng 0–100.
 */
export function evaluateFrame(metrics, targetView = 'chinh_dien') {
  const m = metrics || {}
  const readiness = computeReadiness(m, targetView)
  const brightness = m.brightness ?? 120
  const brightFrac = m.bright_frac ?? 0
  const sharpness = m.sharpness ?? 0
  const noseShift = m.nose_shift ?? 0

  const lightOk = brightness >= EKYC_THRESHOLDS.darkMean && brightFrac <= EKYC_THRESHOLDS.brightFrac
  const sharpThreshold = m.fallback
    ? EKYC_THRESHOLDS.sharpnessFallback
    : EKYC_THRESHOLDS.sharpnessReady
  const sharpOk = sharpness >= sharpThreshold

  if (m.fallback) {
    let prompt = 'Căn khuôn mặt vào khung bầu dục rồi bấm Chụp ngay'
    let reason = 'fallback'
    if (brightness < EKYC_THRESHOLDS.darkMean) {
      prompt = 'Di chuyển tới nơi sáng hơn, tránh ngược sáng'
      reason = 'dark'
    } else if (brightFrac > EKYC_THRESHOLDS.brightFrac) {
      prompt = 'Tránh ánh đèn chiếu thẳng vào mặt, tắt đèn flash'
      reason = 'bright'
    } else if (!sharpOk) {
      prompt = 'Giữ chắc tay để ảnh rõ nét hơn…'
      reason = 'blurry'
    }
    return {
      prompt,
      status: 'fallback',
      tone: reason === 'fallback' ? 'neutral' : 'warn',
      reason,
      readiness,
      checks: [
        { key: 'light', label: 'Ánh sáng', ok: lightOk },
        { key: 'sharpness', label: 'Độ nét', ok: sharpOk },
      ],
    }
  }

  const faceOk = Boolean(m.has_face)
  const ratio = m.face_ratio ?? 0
  const tooFar = faceOk && ratio < EKYC_THRESHOLDS.faceMin
  const tooClose =
    faceOk &&
    (ratio > EKYC_THRESHOLDS.faceMax ||
      (Boolean(m.touches_edge) && ratio > EKYC_THRESHOLDS.faceEdgeMax))
  const offCenter = faceOk && (m.center_offset ?? 0) > EKYC_THRESHOLDS.centerOffsetMax
  const frameOk = faceOk && !tooFar && !tooClose && !offCenter

  const rollOk = faceOk && Math.abs(m.roll_degrees ?? 0) <= EKYC_THRESHOLDS.rollMax
  const poseState = faceOk ? checkTargetPose(m.yaw_ratio ?? 0, targetView) : 'missing'
  const poseOk = faceOk && rollOk && poseState === 'ok'
  const steadyOk = noseShift <= EKYC_THRESHOLDS.noseShiftMax

  const checks = [
    { key: 'face', label: 'Khuôn mặt', ok: faceOk },
    { key: 'light', label: 'Ánh sáng', ok: lightOk },
    { key: 'framing', label: 'Khoảng cách', ok: frameOk },
    { key: 'pose', label: 'Góc mặt', ok: poseOk },
    { key: 'sharpness', label: 'Độ nét', ok: sharpOk && steadyOk },
  ]

  // 1. Không thấy mặt
  if (!faceOk) {
    return {
      prompt: 'Đưa khuôn mặt vào giữa khung bầu dục',
      status: 'guide',
      tone: 'neutral',
      reason: 'no_face',
      readiness,
      checks,
    }
  }
  // 2. Quá tối hoặc quá chói
  if (brightness < EKYC_THRESHOLDS.darkMean) {
    return {
      prompt: 'Di chuyển tới nơi sáng hơn, tránh ngược sáng',
      status: 'guide',
      tone: 'warn',
      reason: 'dark',
      readiness,
      checks,
    }
  }
  if (brightFrac > EKYC_THRESHOLDS.brightFrac) {
    return {
      prompt: 'Tránh ánh đèn chiếu thẳng vào mặt, tắt đèn flash',
      status: 'guide',
      tone: 'warn',
      reason: 'bright',
      readiness,
      checks,
    }
  }
  // 3. Quá xa / quá gần / lệch khung
  if (tooFar) {
    return {
      prompt: 'Đưa điện thoại lại gần hơn',
      status: 'guide',
      tone: 'warn',
      reason: 'too_far',
      readiness,
      checks,
    }
  }
  if (tooClose) {
    return {
      prompt: 'Lùi điện thoại ra một chút',
      status: 'guide',
      tone: 'warn',
      reason: 'too_close',
      readiness,
      checks,
    }
  }
  if (offCenter) {
    return {
      prompt: 'Đưa khuôn mặt vào giữa khung bầu dục',
      status: 'guide',
      tone: 'neutral',
      reason: 'off_center',
      readiness,
      checks,
    }
  }
  // 4. Đầu nghiêng
  if (!rollOk) {
    return {
      prompt: 'Giữ đầu và điện thoại thẳng',
      status: 'guide',
      tone: 'warn',
      reason: 'tilted',
      readiness,
      checks,
    }
  }
  // 5. Góc quay khuôn mặt theo từng bước
  if (poseState !== 'ok') {
    let prompt = 'Nhìn thẳng vào camera'
    if (targetView === 'trai') {
      if (poseState === 'wrong_side') {
        prompt = 'Đang thấy má bên kia — quay nhẹ đầu sang phải để lộ má trái'
      } else if (poseState === 'too_turned') {
        prompt = 'Quay lại một chút, vẫn để thấy cả hai mắt'
      } else {
        prompt = 'Quay nhẹ đầu sang phải để lộ má trái'
      }
    } else if (targetView === 'phai') {
      if (poseState === 'wrong_side') {
        prompt = 'Đang thấy má bên kia — quay nhẹ đầu sang trái để lộ má phải'
      } else if (poseState === 'too_turned') {
        prompt = 'Quay lại một chút, vẫn để thấy cả hai mắt'
      } else {
        prompt = 'Quay nhẹ đầu sang trái để lộ má phải'
      }
    }
    return {
      prompt,
      status: 'guide',
      tone: poseState === 'wrong_side' ? 'warn' : 'neutral',
      reason: poseState,
      readiness,
      checks,
    }
  }
  // 6. Rung / mờ
  if (!sharpOk) {
    return {
      prompt: 'Giữ chắc tay để ảnh rõ nét hơn…',
      status: 'guide',
      tone: 'warn',
      reason: 'blurry',
      readiness,
      checks,
    }
  }
  if (!steadyOk) {
    return {
      prompt: 'Giữ chắc tay trong giây lát…',
      status: 'guide',
      tone: 'neutral',
      reason: 'moving',
      readiness,
      checks,
    }
  }

  // 7. Tất cả tiêu chí đạt chuẩn
  return {
    prompt: 'Giữ yên… đang chụp!',
    status: 'ready',
    tone: 'ready',
    reason: 'ready',
    readiness,
    checks,
  }
}

/**
 * Phân tích 1 khung hình từ thẻ <video> trên canvas 320px để tiết kiệm CPU/pin mobile.
 * Lưu ý: dữ liệu điểm ảnh thô của <video> không bị lật gương (trùng với ảnh capture() gửi lên server);
 * CSS chỉ lật gương phần hiển thị khi camera trước (`facingMode === 'user'`).
 */
export function analyzeVideoFrame({
  video,
  canvas,
  landmarker,
  targetView = 'chinh_dien',
  facingMode = 'user',
  timestampMs,
  prevNose = null,
}) {
  const vw = video.videoWidth
  const vh = video.videoHeight
  if (!vw || !vh) return null

  const scale = Math.min(1, EKYC_ANALYSIS_MAX_SIDE / Math.max(vw, vh))
  const cw = Math.max(32, Math.round(vw * scale))
  const ch = Math.max(32, Math.round(vh * scale))
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw
    canvas.height = ch
  }
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) return null
  ctx.drawImage(video, 0, 0, cw, ch)

  const imageData = ctx.getImageData(0, 0, cw, ch)
  const fallbackRoi = {
    x0: Math.round(cw * 0.22),
    y0: Math.round(ch * 0.12),
    x1: Math.round(cw * 0.78),
    y1: Math.round(ch * 0.88),
  }

  const baseMetrics = {
    min_side: Math.min(vw, vh),
    facing_mode: facingMode,
    fallback: !landmarker,
    has_face: false,
    face_ratio: 0,
    touches_edge: false,
    center_offset: 0,
    yaw_ratio: 0,
    roll_degrees: 0,
    nose_shift: 0,
    brightness: 120,
    bright_frac: 0,
    sharpness: 0,
  }

  if (!landmarker) {
    const roiMetrics = measureRoiImageMetrics(imageData, fallbackRoi)
    const metrics = { ...baseMetrics, ...roiMetrics }
    return {
      metrics,
      evaluation: evaluateFrame(metrics, targetView),
      nose: null,
    }
  }

  let landmarks = null
  try {
    const result = landmarker.detectForVideo(canvas, timestampMs)
    landmarks = result?.faceLandmarks?.[0] || null
  } catch {
    const roiMetrics = measureRoiImageMetrics(imageData, fallbackRoi)
    const metrics = { ...baseMetrics, fallback: true, ...roiMetrics }
    return {
      metrics,
      evaluation: evaluateFrame(metrics, targetView),
      nose: null,
    }
  }

  if (!landmarks || landmarks.length < 468) {
    const roiMetrics = measureRoiImageMetrics(imageData, fallbackRoi)
    const metrics = { ...baseMetrics, has_face: false, ...roiMetrics }
    return {
      metrics,
      evaluation: evaluateFrame(metrics, targetView),
      nose: null,
    }
  }

  let minX = 1
  let maxX = 0
  let minY = 1
  let maxY = 0
  for (let i = 0; i < landmarks.length; i++) {
    const pt = landmarks[i]
    if (pt.x < minX) minX = pt.x
    if (pt.x > maxX) maxX = pt.x
    if (pt.y < minY) minY = pt.y
    if (pt.y > maxY) maxY = pt.y
  }

  const x0 = Math.max(0, Math.floor(minX * cw))
  const y0 = Math.max(0, Math.floor(minY * ch))
  const x1 = Math.min(cw - 1, Math.ceil(maxX * cw))
  const y1 = Math.min(ch - 1, Math.ceil(maxY * ch))

  const r = landmarks[IDX.face_side_r]
  const l = landmarks[IDX.face_side_l]
  const nose = landmarks[IDX.nose_tip]
  const sideDist = Math.hypot((l.x - r.x) * cw, (l.y - r.y) * ch)
  const faceW = targetView === 'chinh_dien' ? sideDist : Math.max(1, x1 - x0)
  const faceRatio = Number((faceW / cw).toFixed(3))

  const touchesEdge = x0 <= 2 || y0 <= 2 || x1 >= cw - 3 || y1 >= ch - 3
  const centerX = (minX + maxX) / 2
  const centerY = (minY + maxY) / 2
  const centerOffset = Number(Math.hypot(centerX - 0.5, centerY - 0.48).toFixed(3))

  // Video frame từ getUserMedia chưa lật gương (trùng với ảnh chụp gửi backend),
  // nên truyền mirrored=false để yaw_ratio khớp hoàn toàn với backend/quality.py.
  const yaw = Number(computeYawRatio(landmarks, cw, ch, false).toFixed(3))
  const roll = computeRollDegrees(landmarks, cw, ch)

  const currentNose = { x: nose.x, y: nose.y }
  const noseShift = prevNose
    ? Number(Math.hypot(currentNose.x - prevNose.x, currentNose.y - prevNose.y).toFixed(4))
    : 0

  const roiMetrics = measureRoiImageMetrics(imageData, { x0, y0, x1, y1 })
  const metrics = {
    ...baseMetrics,
    has_face: true,
    face_ratio: faceRatio,
    touches_edge: touchesEdge,
    center_offset: centerOffset,
    yaw_ratio: yaw,
    roll_degrees: roll,
    nose_shift: noseShift,
    ...roiMetrics,
  }

  return {
    metrics,
    evaluation: evaluateFrame(metrics, targetView),
    nose: currentNose,
  }
}
