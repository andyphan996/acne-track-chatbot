import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import BeforeAfterSlider from './BeforeAfterSlider'
import { Suggestions, Summary, canType } from './Chat'
import { shown, toggle } from './ContextLayers'
import FaceHeatmap from './FaceHeatmap'
import { Result } from './History'
import ResultDashboard from './ResultDashboard'
import { recommendCadence, nextStepGuidance } from './cadence'
import { IDX, computeRollDegrees, computeYawRatio, evaluateFrame } from './ekyc'
import { fit, prepareImage, resolveImageMime } from './image'

function makeLandmarks({
  rx = 0.2,
  ry = 0.5,
  lx = 0.8,
  ly = 0.5,
  nx = 0.5,
  ny = 0.5,
  eyeRx = 0.35,
  eyeRy = 0.4,
  eyeLx = 0.65,
  eyeLy = 0.4,
} = {}) {
  const pts = []
  pts[IDX.face_side_r] = { x: rx, y: ry }
  pts[IDX.face_side_l] = { x: lx, y: ly }
  pts[IDX.nose_tip] = { x: nx, y: ny }
  pts[IDX.eye_outer_r] = { x: eyeRx, y: eyeRy }
  pts[IDX.eye_outer_l] = { x: eyeLx, y: eyeLy }
  return pts
}

const GOOD_FRAME = {
  has_face: true,
  min_side: 720,
  brightness: 135,
  bright_frac: 0.02,
  face_ratio: 0.52,
  touches_edge: false,
  center_offset: 0.05,
  roll_degrees: 2.5,
  yaw_ratio: 0.02,
  sharpness: 36,
  nose_shift: 0.005,
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('Chuẩn bị ảnh', () => {
  it.each([
    [4032, 3024, [2048, 1536]],
    [3000, 4000, [1536, 2048]],
    [500, 800, [500, 800]],
    [2048, 1024, [2048, 1024]],
  ])('giữ tỉ lệ ảnh %i × %i, không phóng ảnh nhỏ', (w, h, size) => {
    expect(fit(w, h)).toEqual(size)
  })
  it.each([
    { name: 'a.HEIC', type: '' },
    { name: 'b', type: 'image/heif' },
  ])('hướng dẫn đổi HEIC sang JPEG trước khi đọc ảnh', async (file) => {
    await expect(prepareImage(file)).rejects.toThrow(/iPhone.*JPEG/)
  })
  it('chặn tệp vượt giới hạn trước khi giải mã', async () => {
    await expect(
      prepareImage({ name: 'a.jpg', type: 'image/jpeg', size: 51 * 1024 ** 2 }),
    ).rejects.toThrow(/50 MB/)
  })
  it.each([
    [{ name: 'anh.jpg', type: '' }, 'image/jpeg'],
    [{ name: 'anh.JPEG', type: '' }, 'image/jpeg'],
    [{ name: 'anh.png', type: '' }, 'image/png'],
    [{ name: 'anh.webp', type: '' }, 'image/webp'],
    [{ name: 'anh.heic', type: '' }, ''],
    [{ name: 'ghi-chu.txt', type: '' }, ''],
    [{ name: 'dong.gif', type: 'image/gif' }, ''],
  ])('nhận diện MIME dự phòng khi file.type rỗng cho %o', (file, expected) => {
    expect(resolveImageMime(file)).toBe(expected)
  })
  it('chấp nhận ảnh có file.type rỗng qua đuôi hợp lệ và vẫn chặn .txt/.heic', async () => {
    await expect(prepareImage({ name: 'note.txt', type: '', size: 128 })).rejects.toThrow(
      /JPG, PNG hoặc WebP/,
    )
    await expect(prepareImage({ name: 'cam.heic', type: '', size: 128 })).rejects.toThrow(
      /iPhone.*JPEG/,
    )
    class FakeImage {
      constructor() {
        this.naturalWidth = 640
        this.naturalHeight = 480
      }
      decode() {
        return Promise.resolve()
      }
    }
    vi.stubGlobal('Image', FakeImage)
    const raw = new File([new Uint8Array([1, 2, 3, 4])], 'camera.webp', { type: '' })
    const prepared = await prepareImage(raw)
    expect(prepared.type).toBe('image/webp')
    expect(prepared.name).toBe('camera.webp')
  })
})

describe('Camera eKYC trực tiếp (ekyc.js)', () => {
  it('tính computeYawRatio đúng cho khung thường và lật gương', () => {
    const frontal = makeLandmarks({ nx: 0.5 })
    expect(computeYawRatio(frontal, 640, 480, false)).toBeCloseTo(0, 5)
    expect(Math.abs(computeYawRatio(frontal, 640, 480, true))).toBeLessThan(1e-5)

    // Mũi lệch về phía má phải (trái ảnh) => thấy rõ má trái (`trai`, yaw âm)
    const leftCheek = makeLandmarks({ nx: 0.32 })
    expect(computeYawRatio(leftCheek, 640, 480, false)).toBeCloseTo(-0.3, 5)
    expect(computeYawRatio(leftCheek, 640, 480, true)).toBeCloseTo(0.3, 5)

    // Mũi lệch về phía má trái (phải ảnh) => thấy rõ má phải (`phai`, yaw dương)
    const rightCheek = makeLandmarks({ nx: 0.68 })
    expect(computeYawRatio(rightCheek, 640, 480, false)).toBeCloseTo(0.3, 5)
    expect(computeYawRatio(rightCheek, 640, 480, true)).toBeCloseTo(-0.3, 5)

    expect(computeYawRatio([], 640, 480, false)).toBe(0)
  })

  it('tính computeRollDegrees chính xác theo độ nghiêng hai khóe mắt ngoài', () => {
    expect(computeRollDegrees(makeLandmarks(), 640, 480)).toBe(0)
    const tilted45 = makeLandmarks({ eyeRx: 0.3, eyeRy: 0.3, eyeLx: 0.5, eyeLy: 0.5 })
    expect(computeRollDegrees(tilted45, 500, 500)).toBeCloseTo(45, 1)
    const flippedEyes = makeLandmarks({ eyeRx: 0.7, eyeRy: 0.4, eyeLx: 0.3, eyeLy: 0.4 })
    expect(computeRollDegrees(flippedEyes, 640, 480)).toBe(0)
  })

  it('ưu tiên câu dẫn theo đúng thứ tự: thiếu mặt → tối/chói → xa/gần → nghiêng → góc → mờ → sẵn sàng', () => {
    // 1. Thiếu mặt ưu tiên cao nhất kể cả khi tối, xa, nghiêng và mờ
    const noFace = evaluateFrame(
      { ...GOOD_FRAME, has_face: false, brightness: 30, roll_degrees: 30, sharpness: 2 },
      'chinh_dien',
    )
    expect(noFace.reason).toBe('no_face')
    expect(noFace.prompt).toContain('giữa khung bầu dục')

    // 2. Quá tối / quá chói ưu tiên trước khoảng cách, nghiêng, góc và mờ
    const dark = evaluateFrame(
      { ...GOOD_FRAME, brightness: 55, face_ratio: 0.15, roll_degrees: 25, sharpness: 5 },
      'chinh_dien',
    )
    expect(dark.reason).toBe('dark')
    expect(dark.prompt).toContain('sáng hơn')

    const bright = evaluateFrame(
      { ...GOOD_FRAME, bright_frac: 0.4, face_ratio: 0.15, roll_degrees: 25, sharpness: 5 },
      'chinh_dien',
    )
    expect(bright.reason).toBe('bright')
    expect(bright.prompt).toContain('flash')

    // 3. Quá xa / quá gần ưu tiên trước nghiêng và mờ
    const tooFar = evaluateFrame(
      { ...GOOD_FRAME, face_ratio: 0.2, roll_degrees: 20, sharpness: 5 },
      'chinh_dien',
    )
    expect(tooFar.reason).toBe('too_far')
    expect(tooFar.prompt).toContain('lại gần hơn')

    const tooClose = evaluateFrame(
      { ...GOOD_FRAME, face_ratio: 0.9, roll_degrees: 20, sharpness: 5 },
      'chinh_dien',
    )
    expect(tooClose.reason).toBe('too_close')
    expect(tooClose.prompt).toContain('Lùi điện thoại')

    // 4. Đầu nghiêng ưu tiên trước sai góc và mờ
    const tilted = evaluateFrame(
      { ...GOOD_FRAME, roll_degrees: 16, yaw_ratio: 0.4, sharpness: 5 },
      'chinh_dien',
    )
    expect(tilted.reason).toBe('tilted')
    expect(tilted.prompt).toContain('đầu và điện thoại thẳng')

    // 5. Sai góc: chính diện / má trái / má phải ưu tiên trước mờ
    const frontalTurned = evaluateFrame(
      { ...GOOD_FRAME, yaw_ratio: 0.35, sharpness: 5 },
      'chinh_dien',
    )
    expect(frontalTurned.reason).toBe('turned')
    expect(frontalTurned.prompt).toContain('Nhìn thẳng')

    const leftNotTurned = evaluateFrame({ ...GOOD_FRAME, yaw_ratio: -0.1, sharpness: 5 }, 'trai')
    expect(leftNotTurned.reason).toBe('not_turned')
    expect(leftNotTurned.prompt).toContain('má trái')

    const leftWrongSide = evaluateFrame({ ...GOOD_FRAME, yaw_ratio: 0.35, sharpness: 5 }, 'trai')
    expect(leftWrongSide.reason).toBe('wrong_side')
    expect(leftWrongSide.prompt).toContain('má bên kia')

    const rightNotTurned = evaluateFrame({ ...GOOD_FRAME, yaw_ratio: 0.1, sharpness: 5 }, 'phai')
    expect(rightNotTurned.reason).toBe('not_turned')
    expect(rightNotTurned.prompt).toContain('má phải')

    const rightWrongSide = evaluateFrame({ ...GOOD_FRAME, yaw_ratio: -0.35, sharpness: 5 }, 'phai')
    expect(rightWrongSide.reason).toBe('wrong_side')
    expect(rightWrongSide.prompt).toContain('má bên kia')

    // 6. Mờ và rung
    const blurry = evaluateFrame({ ...GOOD_FRAME, sharpness: 12 }, 'chinh_dien')
    expect(blurry.reason).toBe('blurry')
    expect(blurry.prompt).toContain('rõ nét')

    const moving = evaluateFrame({ ...GOOD_FRAME, nose_shift: 0.05 }, 'chinh_dien')
    expect(moving.reason).toBe('moving')
    expect(moving.prompt).toContain('Giữ chắc tay')

    // 7. Sẵn sàng cho cả 3 góc
    const readyFront = evaluateFrame(GOOD_FRAME, 'chinh_dien')
    expect(readyFront.status).toBe('ready')
    expect(readyFront.reason).toBe('ready')
    expect(readyFront.prompt).toContain('Giữ yên')
    expect(readyFront.readiness).toBeGreaterThanOrEqual(90)

    const readyLeft = evaluateFrame({ ...GOOD_FRAME, yaw_ratio: -0.45 }, 'trai')
    expect(readyLeft.status).toBe('ready')

    const readyRight = evaluateFrame({ ...GOOD_FRAME, yaw_ratio: 0.45 }, 'phai')
    expect(readyRight.status).toBe('ready')
  })
})

describe('Lịch chụp và bước tiếp theo theo y văn (cadence.js)', () => {
  it('đề xuất 14 ngày khi mới điều trị/nặng/xấu đi và 28 ngày khi nhẹ/ổn định', () => {
    const earlyTreat = recommendCadence({
      visit: {
        created_at: '2026-03-01T10:00:00Z',
        on_treatment: true,
        treatment_start_date: '2026-02-01',
        vision: { severity: 'nhe', counts_by_type: { comedone: 3 } },
      },
      comparison: { status: 'on_dinh', inconclusive: false },
    })
    expect(earlyTreat.days).toBe(14)
    expect(earlyTreat.treatmentWeek).toBe(4)
    expect(earlyTreat.milestonePhase).toBe('early')
    expect(earlyTreat.milestoneLabel).toContain('Tuần 4 / 12 tuần')
    expect(earlyTreat.milestoneLabel).toContain('6–8 tuần')
    expect(earlyTreat.milestoneLabel).toContain('12 tuần')
    expect(earlyTreat.citation).toContain('AAD 2024')
    expect(earlyTreat.citation).toContain('NICE NG198')

    const severe = recommendCadence({
      visit: {
        created_at: '2026-03-01T10:00:00Z',
        on_treatment: false,
        vision: { severity: 'nang', counts_by_type: { nodule: 4 } },
      },
    })
    expect(severe.days).toBe(14)

    const worsening = recommendCadence({
      visit: {
        created_at: '2026-03-01T10:00:00Z',
        on_treatment: false,
        vision: { severity: 'nhe', counts_by_type: { papule: 2 } },
      },
      comparison: { status: 'xau_di', inconclusive: false },
    })
    expect(worsening.days).toBe(14)

    const mildStable = recommendCadence({
      visit: {
        created_at: '2026-03-01T10:00:00Z',
        on_treatment: false,
        vision: { severity: 'nhe', counts_by_type: { comedone: 2 } },
      },
      comparison: { status: 'on_dinh', inconclusive: false },
    })
    expect(mildStable.days).toBe(28)

    const week12Improving = recommendCadence({
      visit: {
        created_at: '2026-04-26T10:00:00Z',
        on_treatment: true,
        treatment_start_date: '2026-02-01',
        vision: { severity: 'nhe', counts_by_type: { comedone: 1 } },
      },
      comparison: { status: 'cai_thien', inconclusive: false },
    })
    expect(week12Improving.days).toBe(28)
    expect(week12Improving.treatmentWeek).toBe(12)
    expect(week12Improving.milestonePhase).toBe('full')
  })

  it('tạo câu hỏi nhanh an toàn, tuyệt đối không chứa tên thuốc kê đơn hay khẳng định chẩn đoán', () => {
    const scenarios = [
      { visit: { on_treatment: false }, comparison: null, daysBetween: null },
      { visit: { on_treatment: false }, comparison: { status: null, inconclusive: false } },
      {
        visit: { on_treatment: false },
        comparison: { status: 'xau_di', inconclusive: true },
        daysBetween: 0,
      },
      {
        visit: {
          created_at: '2026-03-20T10:00:00Z',
          on_treatment: true,
          treatment_start_date: '2026-02-01',
        },
        comparison: { status: 'cai_thien', inconclusive: false },
        daysBetween: 21,
      },
      {
        visit: { on_treatment: false },
        comparison: { status: 'on_dinh', inconclusive: false },
        daysBetween: 14,
      },
      {
        visit: { on_treatment: true, treatment_start_date: '2026-02-01' },
        comparison: { status: 'xau_di', inconclusive: false },
        daysBetween: 14,
      },
      {
        visit: {
          created_at: '2026-05-01T10:00:00Z',
          on_treatment: true,
          treatment_start_date: '2026-02-01',
        },
        comparison: { status: 'khong_dap_ung', inconclusive: false },
        daysBetween: 60,
      },
    ]

    const forbiddenMedicalTerms =
      /\b(isotretinoin|tretinoin|adapalene|differin|klenzit|epiduo|roaccutane|accutane|doxycycline|minocycline|clindamycin|erythromycin|spironolactone|benzoyl|azelaic|tetracycline|kháng sinh|kê đơn|liều dùng|mg)\b|chẩn đoán chắc chắn|bạn chắc chắn bị|khẳng định bạn bị|kết luận bạn mắc/i

    for (const input of scenarios) {
      const guidance = nextStepGuidance(input)
      expect(guidance.headline.length).toBeGreaterThan(5)
      expect(guidance.action.length).toBeGreaterThan(10)
      expect(guidance.prompts.length).toBeGreaterThanOrEqual(2)
      const combined = [guidance.headline, guidance.action, ...guidance.prompts].join(' ')
      expect(combined).not.toMatch(forbiddenMedicalTerms)
    }
  })
})

describe('Trò chuyện', () => {
  it('chỉ nhập câu trắc nghiệm khi bật bộ đọc, vẫn cho hỏi tiếp khi không có tổn thương', () => {
    expect(canType({ done: false }, 'tat')).toBe(false)
    expect(canType({ done: false }, 'that')).toBe(true)
    expect(canType({ done: false, multi_select: true }, 'that')).toBe(false)
    expect(canType({ done: true, probabilities: {} }, 'tat')).toBe(true)
    expect(canType({ done: true, red_flag: 'tu_hai' }, 'that')).toBe(false)
  })
  const visit = {
    created_at: '2026-01-01T10:00:00Z',
    id: 'mau',
    vision: {
      image_size: [640, 480],
      counts_by_region: { cam: 0 },
      counts_by_type: { papule: 0 },
      lesions: [],
      dark_spots: [{ type: 'dark_spot', box: [10, 20, 30, 40] }],
      severity: 'nhe',
      severity_set: ['nhe', 'nang'],
      acne_type_probs: { mun_trung_ca: 1 },
    },
    notes: [{ id: 'da', label: 'Loại da', value_label: 'Da dầu' }],
  }
  it('không phân độ ảnh chỉ có vết thâm kể cả khi dữ liệu cũ có nhãn', () => {
    const html = renderToStaticMarkup(<Summary visit={visit} />)
    expect(html).toContain('0 tổn thương')
    expect(html).toContain('Vết thâm')
    expect(html).toContain('Da dầu')
    expect(html).toContain('Phóng to ảnh đã lưu')
    expect(html).not.toMatch(/Mức độ ước tính|Các mức có thể gặp|Khả năng theo ảnh/)
  })
  it('hiển thị loại tổn thương, không tính vết thâm vào tổng', () => {
    const vision = {
      ...visit.vision,
      lesions: [{ type: 'papule', box: [20, 30, 40, 50] }],
      counts_by_type: { papule: 1 },
    }
    const html = renderToStaticMarkup(<Summary visit={{ ...visit, vision }} />)
    expect(html).toContain('1 tổn thương')
    expect(html).toContain('Sẩn viêm')
    expect(html).toContain('Mức độ ước tính')
    expect(html.match(/<rect/g)).toHaveLength(2)
  })
})

describe('Thành phần trực quan hóa mới (Phase 3)', () => {
  it('FaceHeatmap hiển thị đúng cả chế độ mật độ (count) và biến động (delta)', () => {
    const countHtml = renderToStaticMarkup(
      <FaceHeatmap mode="count" counts={{ tran: 2, ma_trai: 8, ma_phai: 3, mui: 1, cam: 0 }} />,
    )
    expect(countHtml).toContain('is-count')
    expect(countHtml).toContain('Bản đồ mật độ 5 vùng khuôn mặt')
    expect(countHtml).toContain('Tập trung cao nhất:')
    expect(countHtml).toContain('Má trái (8 nốt)')
    expect(countHtml).toContain('Trán')
    expect(countHtml).toContain('Cằm')
    expect(countHtml).not.toContain('<rect')

    const deltaHtml = renderToStaticMarkup(
      <FaceHeatmap
        mode="delta"
        byRegion={{
          tran: { base: 5, new: 2, delta: -3 },
          ma_trai: { base: 4, new: 6, delta: 2 },
          ma_phai: { base: 2, new: 2, delta: 0 },
          mui: { base: 1, new: 1, delta: 0 },
          cam: { base: 3, new: 1, delta: -2 },
        }}
      />,
    )
    expect(deltaHtml).toContain('is-delta')
    expect(deltaHtml).toContain('Bản đồ thay đổi 5 vùng khuôn mặt')
    expect(deltaHtml).toContain('-3')
    expect(deltaHtml).toContain('+2')
    expect(deltaHtml).toContain('Giảm')
    expect(deltaHtml).toContain('Giữ nguyên')
    expect(deltaHtml).toContain('Tăng')
  })

  it('ResultDashboard hiển thị thang mức độ 4 nấc khi có tổn thương và ẩn khi 0 tổn thương', () => {
    const withLesions = renderToStaticMarkup(
      <ResultDashboard
        visitId="scan-1"
        createdAt="2026-03-01T08:00:00Z"
        demo
        vision={{
          image_size: [640, 480],
          counts_by_region: { tran: 2, ma_trai: 4, ma_phai: 1, mui: 0, cam: 1 },
          counts_by_type: { comedone: 5, papule: 3 },
          lesions: [
            { type: 'comedone', box: [10, 10, 20, 20] },
            { type: 'papule', box: [30, 30, 45, 45] },
          ],
          dark_spots: [{ type: 'dark_spot', box: [50, 50, 60, 60] }],
          severity: 'trung_binh',
          severity_set: ['nhe', 'trung_binh'],
          acne_type_probs: { mun_trung_ca: 0.72, viem_nang_long: 0.18, khac: 0.02 },
        }}
      />,
    )
    expect(withLesions).toContain('8 tổn thương')
    expect(withLesions).toContain('1 vết thâm')
    expect(withLesions).toContain('Dữ liệu minh họa')
    expect(withLesions).toContain('rd-sev-scale')
    expect(withLesions).toContain('Nhẹ')
    expect(withLesions).toContain('Trung bình')
    expect(withLesions).toContain('Nặng')
    expect(withLesions).toContain('Rất nặng')
    expect(withLesions).toContain('dao động từ Nhẹ đến Trung bình')
    expect(withLesions).toContain('Gợi ý ban đầu từ ảnh')
    expect(withLesions).toContain('Mụn trứng cá')
    expect(withLesions).not.toContain('Khác')

    const zeroLesions = renderToStaticMarkup(
      <ResultDashboard
        visitId="scan-0"
        createdAt="2026-03-01T08:00:00Z"
        vision={{
          image_size: [640, 480],
          counts_by_region: { tran: 0, ma_trai: 0, ma_phai: 0, mui: 0, cam: 0 },
          counts_by_type: { comedone: 0 },
          lesions: [],
          dark_spots: [{ type: 'dark_spot', box: [50, 50, 60, 60] }],
          severity: 'trung_binh',
          severity_set: ['trung_binh'],
          acne_type_probs: { mun_trung_ca: 0.9 },
        }}
      />,
    )
    expect(zeroLesions).toContain('0 tổn thương')
    expect(zeroLesions).toContain('1 vết thâm')
    expect(zeroLesions).not.toContain('rd-sev-scale')
    expect(zeroLesions).not.toContain('Mức độ ước tính')
    expect(zeroLesions).not.toContain('Gợi ý ban đầu từ ảnh')
  })

  it('BeforeAfterSlider hiển thị nút Kéo rèm / Song song và thanh kéo có role="slider"', () => {
    const html = renderToStaticMarkup(
      <BeforeAfterSlider
        baseSrc="/api/scans/a/image"
        baseLabel="Lần đầu"
        baseCount={19}
        baseTime="01/03/2026 08:00"
        newSrc="/api/scans/b/image"
        newLabel="Đã chọn"
        newCount={12}
        newTime="15/03/2026 08:00"
        viewKey="a-b-chinh_dien"
      />,
    )
    expect(html).toContain('Kéo rèm')
    expect(html).toContain('Song song')
    expect(html).toMatch(/aria-pressed="true"[^>]*>[^<]*<svg[\s\S]*?Kéo rèm/)
    expect(html).toMatch(/aria-pressed="false"[^>]*>[^<]*<svg[\s\S]*?Song song/)
    expect(html).toContain('role="slider"')
    expect(html).toContain('aria-valuemin="0"')
    expect(html).toContain('aria-valuemax="100"')
    expect(html).toContain('aria-valuenow="50"')
    expect(html).toContain('aria-label="So sánh Lần đầu và Đã chọn"')
    expect(html).toContain('Lần đầu · 19 tổn thương')
    expect(html).toContain('Đã chọn · 12 tổn thương')
  })
})

it('không kết luận diễn tiến từ hai ảnh cùng ngày', () => {
  const data = {
    status: 'xau_di',
    inconclusive: true,
    warnings: ['Cùng ngày'],
    reasons: [],
    by_region: {},
    new: 1,
    healed: 0,
    persisted: 1,
  }
  const html = renderToStaticMarkup(<Result data={data} />)
  expect(html).toContain('Cùng ngày')
  expect(html).toContain('Chưa đủ thời gian đánh giá')
  expect(html).not.toContain('Xấu đi')
})

describe('Ba lớp câu hỏi', () => {
  const groups = [
    {
      id: 'san_pham',
      questions: [{ id: 'kem_tron' }, { id: 'ngung_kem', requires: { kem_tron: 'co' } }],
    },
  ]
  it('chỉ hiện câu hỏi phụ khi câu gốc được chọn đúng', () => {
    const q = groups[0].questions[1]
    expect(shown(q, {})).toBe(false)
    expect(shown(q, { kem_tron: 'khong' })).toBe(false)
    expect(shown(q, { kem_tron: 'co' })).toBe(true)
  })
  it('bỏ câu trả lời phụ khi đổi câu gốc, bấm lại để bỏ chọn', () => {
    let c = toggle(groups, {}, 'kem_tron', 'co')
    c = toggle(groups, c, 'ngung_kem', 'co')
    expect(c).toEqual({ kem_tron: 'co', ngung_kem: 'co' })
    expect(toggle(groups, c, 'kem_tron', 'khong')).toEqual({ kem_tron: 'khong' })
    expect(toggle(groups, c, 'kem_tron', 'co')).toEqual({})
  })
})

describe('Câu hỏi gợi ý', () => {
  const items = ['Bao lâu thì mụn đỡ?', 'Khi nào mình nên đi khám?']

  it('ẩn câu người dùng đã hỏi', () => {
    const html = renderToStaticMarkup(
      <Suggestions items={items} asked={[{ role: 'user', text: items[0] }]} onPick={() => {}} />,
    )
    expect(html).not.toContain(items[0])
    expect(html).toContain(items[1])
  })

  it('không hiện gì khi đã hỏi hết hoặc không có gợi ý', () => {
    const asked = items.map((text) => ({ role: 'user', text }))
    expect(
      renderToStaticMarkup(<Suggestions items={items} asked={asked} onPick={() => {}} />),
    ).toBe('')
    expect(renderToStaticMarkup(<Suggestions items={undefined} onPick={() => {}} />)).toBe('')
  })

  it('câu của trợ lý trùng chữ không làm mất gợi ý', () => {
    const html = renderToStaticMarkup(
      <Suggestions
        items={items}
        asked={[{ role: 'assistant', text: items[0] }]}
        onPick={() => {}}
      />,
    )
    expect(html).toContain(items[0])
  })
})
