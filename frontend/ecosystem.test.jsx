import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import Capture, { shouldShowQuotaPrompt } from './Capture'
import CareRecommendations, { ClinicBookingModal, ClinicCard } from './CareRecommendations'
import EmbedWidget, {
  CATEGORY_LABELS as EMBED_CATEGORY_LABELS,
  formatProductCategory,
  isStoredTokenValid,
  parseErrorMessage,
} from './EmbedWidget'
import PartnerDemo from './PartnerDemo'
import PartnerPortal, { AiSummaryDrawer, parseAiSummary, parseApiError } from './PartnerPortal'
import ProductShield, { extractPresetForm, resolveSkinContextSummary } from './ProductShield'
import ResultDashboard from './ResultDashboard'
import VettingBadge, { pillarStatus } from './VettingBadge'
import { api, detectAppMode, formatApiDetail, parseRoute } from './main'

const CLEAN_VETTING = {
  score: 92,
  status: 'dat',
  status_label: 'Đạt kiểm duyệt',
  hard_fail: false,
  hard_fail_reasons: [],
  summary: 'Sản phẩm đạt chuẩn an toàn 4 trụ cột với bảng thành phần dịu nhẹ.',
  pillars: [
    {
      id: 'ingredients',
      name: 'Thành phần nguyên liệu (INCI)',
      score: 36,
      max_score: 40,
      status: 'pass',
      findings: ['Có hoạt chất dịu nhẹ: Niacinamide, Panthenol'],
    },
    {
      id: 'manufacturing',
      name: 'Sản xuất & Nguồn gốc',
      score: 20,
      max_score: 20,
      status: 'pass',
      findings: ['Đầy đủ số công bố mỹ phẩm và chứng nhận CGMP'],
    },
    {
      id: 'packaging',
      name: 'Bao bì & Nhãn phụ',
      score: 18,
      max_score: 20,
      status: 'pass',
      findings: ['Đầy đủ bảng thành phần INCI, số lô, hạn dùng và nhãn phụ tiếng Việt'],
    },
    {
      id: 'claims',
      name: 'Trung thực mô tả & Chống quảng cáo "Lang băm"',
      score: 18,
      max_score: 20,
      status: 'pass',
      findings: ['Mô tả công dụng trung thực, không thổi phồng'],
    },
  ],
}

const WARN_VETTING = {
  score: 64,
  status: 'canh_bao',
  status_label: 'Cảnh báo',
  hard_fail: false,
  hard_fail_reasons: [],
  summary: 'Thiếu một số thông tin nguồn gốc hoặc chứa chất dễ gây kích ứng.',
  pillars: [
    {
      id: 'ingredients',
      name: 'Thành phần nguyên liệu (INCI)',
      score: 24,
      max_score: 40,
      status: 'warn',
      findings: ['Phát hiện Alcohol Denat có thể gây khô rát da mụn viêm'],
    },
    {
      id: 'manufacturing',
      name: 'Sản xuất & Nguồn gốc',
      score: 12,
      max_score: 20,
      status: 'warn',
      findings: ['Chưa ghi rõ tiêu chuẩn CGMP / ISO 22716'],
    },
    {
      id: 'packaging',
      name: 'Bao bì & Nhãn phụ',
      score: 14,
      max_score: 20,
      status: 'warn',
      findings: ['Thiếu thông tin nhãn phụ tiếng Việt'],
    },
    {
      id: 'claims',
      name: 'Trung thực mô tả & Chống quảng cáo "Lang băm"',
      score: 14,
      max_score: 20,
      status: 'warn',
      findings: ['Một cụm từ quảng cáo cần tiết chế'],
    },
  ],
}

const HARD_FAIL_VETTING = {
  score: 10,
  status: 'tu_choi',
  status_label: 'Từ chối',
  hard_fail: true,
  hard_fail_reasons: [
    'Phát hiện chất cấm: Clobetasol Propionate (Corticoid nhóm rất mạnh).',
    'Phát hiện dấu hiệu quảng cáo kem trộn / thuốc rượu bào mòn cấp tốc.',
  ],
  summary: 'Sản phẩm bị từ chối tự động do vi phạm chất cấm và quảng cáo lang băm.',
  pillars: [
    {
      id: 'ingredients',
      name: 'Thành phần nguyên liệu (INCI)',
      score: 0,
      max_score: 40,
      status: 'fail',
      findings: ['Chứa Clobetasol Propionate — cấm dùng trong mỹ phẩm OTC'],
    },
    {
      id: 'manufacturing',
      name: 'Sản xuất & Nguồn gốc',
      score: 0,
      max_score: 20,
      status: 'fail',
      findings: ['Không có số công bố mỹ phẩm'],
    },
    {
      id: 'packaging',
      name: 'Bao bì & Nhãn phụ',
      score: 10,
      max_score: 20,
      status: 'warn',
      findings: ['Bao bì thiếu số lô và nhãn phụ tiếng Việt'],
    },
    {
      id: 'claims',
      name: 'Trung thực mô tả & Chống quảng cáo "Lang băm"',
      score: 0,
      max_score: 20,
      status: 'fail',
      findings: ['Quảng cáo kem trộn, trắng bật tông sau 3 ngày'],
    },
  ],
}

const DEMO_CLINIC = {
  id: 'pk-minh-khang',
  name: 'Phòng khám Da liễu Minh Khang (Demo)',
  type: 'clinic',
  tagline: 'Thăm khám mụn chuẩn y khoa',
  doctor_lead: 'BS. CKII Nguyễn Minh Khang (Minh họa)',
  address: '128 Nguyễn Đình Chiểu, Quận 3, TP. HCM',
  hours: '08:30 – 20:00',
  phone: '028 3900 1234',
  services: ['Khám bác sĩ da liễu & soi da', 'Tư vấn phục hồi hàng rào da'],
  slots: ['09:00', '14:30'],
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('VettingBadge (Thẻ điểm kiểm duyệt 4 trụ cột)', () => {
  it('hiển thị trạng thái Đạt mở rộng đủ 4 trụ cột và thanh tiến độ khi không compact', () => {
    const html = renderToStaticMarkup(<VettingBadge vetting={CLEAN_VETTING} />)
    expect(html).toContain('vb-pass')
    expect(html).toContain('Đạt')
    expect(html).toContain('92/100')
    expect(html).toContain('aria-expanded="true"')
    expect(html).toContain('Điểm chi tiết 4 trụ cột kiểm duyệt')
    expect(html).toContain('36/40')
    expect(html).toContain('Niacinamide, Panthenol')
    expect(html).not.toContain('Hard-Fail')
  })

  it('thu gọn bảng 4 trụ cột khi compact=true', () => {
    const html = renderToStaticMarkup(<VettingBadge vetting={CLEAN_VETTING} compact expandable />)
    expect(html).toContain('is-compact')
    expect(html).toContain('aria-expanded="false"')
    expect(html).toContain('92/100')
    expect(html).not.toContain('Điểm chi tiết 4 trụ cột kiểm duyệt')
  })

  it('hiển thị trạng thái Cảnh báo với tông màu cảnh báo', () => {
    const html = renderToStaticMarkup(<VettingBadge vetting={WARN_VETTING} />)
    expect(html).toContain('vb-warn')
    expect(html).toContain('Cảnh báo')
    expect(html).toContain('64/100')
    expect(html).toContain('Alcohol Denat')
  })

  it('hiển thị khung đỏ cảnh báo Từ chối tự động khi sản phẩm bị Từ chối', () => {
    const html = renderToStaticMarkup(<VettingBadge vetting={HARD_FAIL_VETTING} />)
    expect(html).toContain('vb-fail')
    expect(html).toContain('Từ chối')
    expect(html).toContain('10/100')
    expect(html).toContain('Cảnh báo vi phạm nghiêm trọng — Từ chối tự động')
    expect(html).toContain('aria-controls=')
    expect(html).toContain('role="alert"')
    expect(html).toContain('Clobetasol Propionate')
    expect(html).toContain('kem trộn')
  })

  it('pillarStatus áp dụng đúng ngưỡng 75% / 45% khớp backend vetting.py', () => {
    expect(pillarStatus({ score: 15, max_score: 20 })).toBe('pass')
    expect(pillarStatus({ score: 9, max_score: 20 })).toBe('warn')
    expect(pillarStatus({ score: 8, max_score: 20 })).toBe('fail')
    expect(pillarStatus({ score: 18, max_score: 40 })).toBe('warn')
    expect(pillarStatus({ score: 17, max_score: 40 })).toBe('fail')
    expect(pillarStatus({ score: 20, max_score: 20, status: 'fail' })).toBe('fail')
  })

  it('không lỗi khi thiếu dữ liệu vetting', () => {
    expect(renderToStaticMarkup(<VettingBadge vetting={null} />)).toBe('')
  })
})

describe('ProductShield (Tab Soi sản phẩm & Lá chắn Kem Trộn)', () => {
  it('render đầy đủ vùng tải ảnh, biểu mẫu chỉnh sửa và nhãn miễn phí không giới hạn', () => {
    const fakeApi = vi.fn(() => Promise.resolve({ presets: [] }))
    const html = renderToStaticMarkup(
      <ProductShield api={fakeApi} navigate={() => {}} latestScanId="scan-42" />,
    )
    expect(html).toContain('Soi sản phẩm &amp; Lá chắn chống Kem Trộn')
    expect(html).toContain('Miễn phí không giới hạn')
    expect(html).toContain('Chọn ảnh / chụp màn hình')
    expect(html).toContain('Bảng thành phần (INCI)')
    expect(html).toContain('Số công bố mỹ phẩm (CBMP)')
    expect(html).toContain('Đánh giá an toàn &amp; độ hợp da')
  })

  it('resolveSkinContextSummary đọc đúng skinCtx.top_type và fallback top_acne_type', () => {
    expect(resolveSkinContextSummary({ top_type: 'mun_nam', severity: 'trung_binh' })).toBe(
      'Mụn nấm · Trung bình',
    )
    expect(
      resolveSkinContextSummary({ top_acne_type: 'mun_trung_ca', severity_label: 'Nhẹ' }),
    ).toBe('Mụn trứng cá · Nhẹ')
    expect(resolveSkinContextSummary(null)).toBe('')
  })

  it('extractPresetForm chuẩn hóa mảng thành phần và cờ bao bì', () => {
    const form = extractPresetForm({
      id: 'preset_clean',
      payload: {
        name: 'Gel rửa mặt mẫu',
        category: 'sua_rua_mat',
        ingredients: ['Aqua', 'Niacinamide'],
        claims: ['Làm sạch dịu nhẹ'],
        packaging_complete: false,
        has_inci_label: true,
      },
    })
    expect(form.ingredients).toBe('Aqua, Niacinamide')
    expect(form.claims).toBe('Làm sạch dịu nhẹ')
    expect(form.packaging_complete).toBe(false)
    expect(form.has_inci_label).toBe(true)
    expect(form.has_vn_sublabel).toBe(false)
  })
})

describe('CareRecommendations & đặt lịch phòng khám', () => {
  it('ẩn hoàn toàn khi chưa có scanId và render khung Demo rõ ràng khi có scanId', () => {
    const fakeApi = vi.fn(() => Promise.resolve({}))
    expect(renderToStaticMarkup(<CareRecommendations api={fakeApi} scanId="" />)).toBe('')

    const html = renderToStaticMarkup(
      <CareRecommendations api={fakeApi} scanId="scan-1" revision={0} demo />,
    )
    expect(html).toContain('Định hướng chăm sóc &amp; Phòng khám')
    expect(html).toContain('Đối tác &amp; sản phẩm minh họa (Demo)')
    expect(html).toContain('Phiên mẫu')
  })

  it('ClinicCard hiển thị đủ thông tin phòng khám minh họa và lớp ưu tiên khi khóa an toàn', () => {
    const html = renderToStaticMarkup(
      <ClinicCard clinic={DEMO_CLINIC} priority onBook={() => {}} />,
    )
    expect(html).toContain('is-priority')
    expect(html).toContain('Phòng khám Da liễu Minh Khang (Demo)')
    expect(html).toContain('Khám bác sĩ da liễu &amp; soi da')
    expect(html).toContain('Đặt lịch khám / tư vấn (Demo)')
  })

  it('ClinicBookingModal hiển thị ô đính kèm Phiếu tóm tắt AI khi có scanId và ẩn khi không có', () => {
    const withScan = renderToStaticMarkup(
      <ClinicBookingModal
        api={vi.fn()}
        clinic={DEMO_CLINIC}
        scanId="scan-99"
        source="b2c"
        onClose={() => {}}
      />,
    )
    expect(withScan).toContain('Đính kèm Phiếu tóm tắt AI')
    expect(withScan).toContain('Xác nhận đặt lịch (Demo)')

    const withoutScan = renderToStaticMarkup(
      <ClinicBookingModal
        api={vi.fn()}
        clinic={DEMO_CLINIC}
        scanId={null}
        source="b2c"
        onClose={() => {}}
      />,
    )
    expect(withoutScan).not.toContain('Đính kèm Phiếu tóm tắt AI')
  })
})

describe('ResultDashboard bổ sung PIE/PIH và cảnh báo hàng rào da', () => {
  const baseVision = {
    image_size: [640, 480],
    counts_by_region: { tran: 1, ma_trai: 2, ma_phai: 0, mui: 0, cam: 1 },
    counts_by_type: { comedone: 3, papule: 1 },
    lesions: [{ type: 'papule', box: [20, 20, 35, 35] }],
    dark_spots: [{ type: 'dark_spot', box: [50, 50, 62, 62] }],
    severity: 'nhe',
    severity_set: ['nhe'],
    acne_type_probs: { mun_trung_ca: 0.85 },
  }

  it('hiển thị tách Thâm đỏ PIE / Thâm nâu PIH và cảnh báo nghi kích ứng', () => {
    const html = renderToStaticMarkup(
      <ResultDashboard
        visitId="scan-pie"
        createdAt="2027-01-02T09:00:00Z"
        vision={{
          ...baseVision,
          post_acne_breakdown: { pie_red: 4, pih_brown: 2 },
          skin_barrier_alert: {
            level: 'nghi_kich_ung',
            erythema_score: 0.72,
            note: 'Nền da có dấu hiệu đỏ lan tỏa nhẹ.',
          },
        }}
      />,
    )
    expect(html).toContain('Thâm đỏ PIE:')
    expect(html).toContain('Thâm nâu PIH:')
    expect(html).toContain('Lưu ý hàng rào da nghi kích ứng (tham khảo)')
    expect(html).toContain('Nền da có dấu hiệu đỏ lan tỏa nhẹ.')
  })

  it('ẩn cảnh báo hàng rào da khi ở mức bình thường', () => {
    const html = renderToStaticMarkup(
      <ResultDashboard
        visitId="scan-normal"
        createdAt="2027-01-02T09:00:00Z"
        vision={{
          ...baseVision,
          skin_barrier_alert: { level: 'binh_thuong', erythema_score: 0.1 },
        }}
      />,
    )
    expect(html).not.toContain('rd-barrier-alert')
  })
})

describe('Định tuyến đa cổng (main.jsx) & xử lý lỗi API', () => {
  it.each([
    ['/', 'b2c'],
    ['', 'b2c'],
    ['/embed', 'embed'],
    ['/embed?partner=pk-minh-khang', 'embed'],
    ['/partner-demo', 'partner-demo'],
    ['/partner-demo?partner=duoc-my-pham-lanh-da', 'partner-demo'],
    ['/partner', 'partner'],
    ['/partner?partner=pk-minh-khang', 'partner'],
  ])('detectAppMode(%s) -> %s', (pathname, expected) => {
    expect(detectAppMode(pathname)).toBe(expected)
  })

  it('parseRoute phân tách đúng trang, mã lần chụp và câu hỏi điền sẵn', () => {
    expect(parseRoute('')).toEqual({ page: 'capture', id: undefined, prefill: '' })
    expect(parseRoute('shield')).toEqual({ page: 'shield', id: undefined, prefill: '' })
    expect(parseRoute('chat/scan-123')).toEqual({ page: 'chat', id: 'scan-123', prefill: '' })
    expect(parseRoute('chat/scan%201?q=C%C3%B3%20n%C3%AAn%20kh%C3%A1m%3F')).toEqual({
      page: 'chat',
      id: 'scan 1',
      prefill: 'Có nên khám?',
    })
    expect(parseRoute('chat/%E0%A4%A')).toEqual({ page: 'chat', id: '%E0%A4%A', prefill: '' })
  })

  it('api() truyền mã trạng thái 402 và dữ liệu detail.message cho quota_exceeded', async () => {
    const detail = {
      code: 'quota_exceeded',
      message: 'Bạn đã dùng hết lượt phân tích ảnh miễn phí trong tuần này.',
      quota: { remaining: 0, limit: 3 },
    }
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 402,
        json: async () => ({ detail }),
      }),
    )
    await expect(api('/api/scans', { method: 'POST' })).rejects.toMatchObject({
      status: 402,
      message: detail.message,
      data: detail,
    })
  })

  it('formatApiDetail / api() / parseErrorMessage / parseApiError phân tích đúng mảng lỗi 422', async () => {
    const detail422 = [
      { loc: ['body', 'patient_name'], msg: 'phải có ít nhất 2 ký tự' },
      { loc: ['body', 'contact'], msg: 'phải có ít nhất 4 ký tự' },
    ]
    const expected =
      'Họ và tên: phải có ít nhất 2 ký tự · Số điện thoại hoặc Zalo: phải có ít nhất 4 ký tự'
    expect(formatApiDetail(detail422)).toBe(expected)
    expect(parseErrorMessage({ detail: detail422 })).toBe(expected)
    expect(
      parseApiError({
        detail: [{ loc: ['body', 'name'], msg: 'không được bỏ trống' }],
      }),
    ).toBe('Tên sản phẩm: không được bỏ trống')

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 422,
        json: async () => ({ detail: detail422 }),
      }),
    )
    await expect(api('/api/bookings', { method: 'POST' })).rejects.toMatchObject({
      status: 422,
      message: expected,
    })
  })

  it('Capture shouldShowQuotaPrompt xóa lời nhắc 402 ngay khi lượt còn lại tăng sau khi nhập mã', () => {
    expect(shouldShowQuotaPrompt({ remaining: 0 }, null)).toBe(true)
    expect(shouldShowQuotaPrompt({ remaining: 3 }, null)).toBe(false)
    // Gặp 402 lúc remaining=0, sau khi nhập MINHKHANG-DEMO còn 5 lượt -> tự ẩn ngay
    expect(shouldShowQuotaPrompt({ remaining: 0 }, 0)).toBe(true)
    expect(shouldShowQuotaPrompt({ remaining: 5 }, 0)).toBe(false)
    // Gặp 402 lúc remaining chưa rõ ('unknown'), sau khi tải lại remaining=5 -> ẩn
    expect(shouldShowQuotaPrompt({ remaining: 5 }, 'unknown')).toBe(false)
    expect(shouldShowQuotaPrompt({ remaining: 0 }, 'unknown')).toBe(true)
    // Chưa có object quota nhưng vừa bị 402 -> hiện lời nhắc
    expect(shouldShowQuotaPrompt(null, 0)).toBe(true)
    expect(shouldShowQuotaPrompt(null, null)).toBe(false)
    // Component Capture vẫn import hợp lệ
    expect(typeof Capture).toBe('function')
  })
})

describe('Thành phần B2B & Widget nhúng render an toàn không cần DOM', () => {
  it('EmbedWidget render giao diện nhúng gọn, nhãn Đối tác minh họa (Demo) và hỗ trợ nhãn khac', () => {
    const html = renderToStaticMarkup(<EmbedWidget partnerId="pk-minh-khang" />)
    expect(html).toContain('Phòng khám Da liễu Minh Khang (Demo)')
    expect(html).toContain('Đối tác minh họa (Demo)')
    expect(html).toContain('Vận hành bởi')
    expect(html).toContain('AcneTrack')
    expect(html).toContain('Đặt lịch')
    expect(html).toContain('role="tablist"')
    expect(html).toContain('aria-controls="ew-panel-1"')

    expect(EMBED_CATEGORY_LABELS.khac).toBe('Chăm sóc khác')
    expect(EMBED_CATEGORY_LABELS.serum_kem_duong).toBe('Serum / Kem dưỡng')
    expect(formatProductCategory({ category: 'khac' })).toBe('Chăm sóc khác')
    expect(formatProductCategory({ category: 'khac', category_label: 'Nhãn riêng' })).toBe(
      'Nhãn riêng',
    )

    const mkToken = (claims) =>
      `${btoa(JSON.stringify(claims)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')}.sig`
    const nowSec = 1_800_000_000
    expect(
      isStoredTokenValid(
        mkToken({ partner_id: 'pk-minh-khang', exp: nowSec + 3600 }),
        'pk-minh-khang',
        nowSec,
      ),
    ).toBe(true)
    expect(
      isStoredTokenValid(
        mkToken({ partner_id: 'other-partner', exp: nowSec + 3600 }),
        'pk-minh-khang',
        nowSec,
      ),
    ).toBe(false)
    expect(
      isStoredTokenValid(
        mkToken({ partner_id: 'pk-minh-khang', exp: nowSec + 30 }),
        'pk-minh-khang',
        nowSec,
      ),
    ).toBe(false)
    expect(isStoredTokenValid('invalid-token', 'pk-minh-khang', nowSec)).toBe(false)
  })

  it('PartnerDemo render website đối tác mẫu với iframe /embed?partner=... và skip-link', () => {
    const html = renderToStaticMarkup(<PartnerDemo />)
    expect(html).toContain('Trang minh họa website đối tác nhúng Widget AcneTrack (Demo)')
    expect(html).toContain('class="skip-link"')
    expect(html).toContain('id="main-content"')
    expect(html).toContain('<iframe')
    expect(html).toContain('/embed?partner=pk-minh-khang')
    expect(html).toContain('allow="camera"')
  })

  it('PartnerPortal render Cổng Đối tác B2B với <h1>, skip-link, 4 tab WAI-ARIA và nhãn Demo', () => {
    const html = renderToStaticMarkup(<PartnerPortal />)
    expect(html).toContain('<h1 class="pp-brand-title">')
    expect(html).toContain('AcneTrack · Cổng Đối tác B2B')
    expect(html).toContain('class="skip-link"')
    expect(html).toContain('id="main-content"')
    expect(html).toContain('role="tablist"')
    expect(html).toContain('role="tabpanel"')
    expect(html).toContain('Đối tác minh họa (Demo)')
    expect(html).toContain('Lịch hẹn từ Widget')
    expect(html).toContain('Kiểm duyệt SP 4 trụ cột')
    expect(html).toContain('Mã nhúng Widget')
    expect(html).toContain('Gói tài trợ &amp; Phân tách B2B')
  })

  it('AiSummaryDrawer hiển thị nhãn Dữ liệu minh họa (Demo) và phân tích chuỗi JSON', () => {
    expect(parseAiSummary('{"severity":"nhe","demo":true}')).toEqual({
      severity: 'nhe',
      demo: true,
    })
    const html = renderToStaticMarkup(
      <AiSummaryDrawer
        defaultOpen
        summary={{
          demo: true,
          severity: 'nhe',
          severity_label: 'Nhẹ',
          total_lesions: 5,
          dark_spots_count: 2,
          top_type: 'mun_trung_ca',
        }}
      />,
    )
    expect(html).toContain('Dữ liệu minh họa (Demo)')
    expect(html).toContain('5 tổn thương')
    expect(html).toContain('Mụn trứng cá')
  })
})
