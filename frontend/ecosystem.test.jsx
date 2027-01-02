import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import CareRecommendations, { ClinicBookingModal, ClinicCard } from './CareRecommendations'
import EmbedWidget from './EmbedWidget'
import PartnerDemo from './PartnerDemo'
import PartnerPortal from './PartnerPortal'
import ProductShield from './ProductShield'
import ResultDashboard from './ResultDashboard'
import VettingBadge from './VettingBadge'
import { api, detectAppMode, parseRoute } from './main'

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

  it('hiển thị khung đỏ cảnh báo Hard-Fail khi sản phẩm bị Từ chối', () => {
    const html = renderToStaticMarkup(<VettingBadge vetting={HARD_FAIL_VETTING} />)
    expect(html).toContain('vb-fail')
    expect(html).toContain('Từ chối')
    expect(html).toContain('10/100')
    expect(html).toContain('Từ chối tự động (Hard-Fail)')
    expect(html).toContain('role="alert"')
    expect(html).toContain('Clobetasol Propionate')
    expect(html).toContain('kem trộn')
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
})

describe('Thành phần B2B & Widget nhúng render an toàn không cần DOM', () => {
  it('EmbedWidget render giao diện nhúng gọn và nhãn Đối tác minh họa', () => {
    const html = renderToStaticMarkup(<EmbedWidget partnerId="pk-minh-khang" />)
    expect(html).toContain('Phòng khám Da liễu Minh Khang (Demo)')
    expect(html).toContain('Đối tác minh họa · Powered by AcneTrack')
    expect(html).toContain('Đặt lịch')
  })

  it('PartnerDemo render website đối tác mẫu với iframe /embed?partner=...', () => {
    const html = renderToStaticMarkup(<PartnerDemo />)
    expect(html).toContain('Trang minh họa website đối tác nhúng Widget AcneTrack (Demo)')
    expect(html).toContain('<iframe')
    expect(html).toContain('/embed?partner=pk-minh-khang')
    expect(html).toContain('allow="camera"')
  })

  it('PartnerPortal render Cổng Đối tác B2B với 4 tab và nhãn Demo', () => {
    const html = renderToStaticMarkup(<PartnerPortal />)
    expect(html).toContain('AcneTrack · Cổng Đối tác B2B')
    expect(html).toContain('Đối tác minh họa (Demo)')
    expect(html).toContain('Lịch hẹn từ Widget')
    expect(html).toContain('Kiểm duyệt SP 4 trụ cột')
    expect(html).toContain('Mã nhúng Widget')
    expect(html).toContain('Gói tài trợ &amp; Phân tách B2B')
  })
})
