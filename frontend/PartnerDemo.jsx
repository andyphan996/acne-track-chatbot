import React, { useEffect, useState } from 'react'
import {
  Building2,
  CheckCircle2,
  Clock,
  ExternalLink,
  Home,
  LayoutDashboard,
  MapPin,
  Phone,
  ShieldCheck,
  Sparkles,
  Stethoscope,
} from 'lucide-react'
import './partner.css'

const FALLBACK_PARTNERS = [
  {
    id: 'pk-minh-khang',
    name: 'Phòng khám Da liễu Minh Khang (Demo)',
    type: 'clinic',
    demo: true,
    tagline: 'Chuyên khoa điều trị mụn chuẩn y khoa · Minh bạch phác đồ & sản phẩm an toàn',
    address: '128 Nguyễn Đình Chiểu, Quận 3, TP. Hồ Chí Minh (Địa chỉ minh họa)',
    phone: '1900 0000 (Số minh họa Demo)',
    hours: '08:00 – 20:00 (Thứ 2 – Chủ Nhật)',
    sponsor_code: 'MINHKHANG-DEMO',
    services: [
      'Khám bác sĩ da liễu & soi da chuyên sâu',
      'Tư vấn phác đồ trị mụn & phục hồi hàng rào da',
      'Tái khám theo dõi đáp ứng điều trị',
    ],
  },
  {
    id: 'duoc-my-pham-lanh-da',
    name: 'Dược mỹ phẩm Lành Da (Demo)',
    type: 'pharmacy',
    demo: true,
    tagline: 'Hệ thống tư vấn dược mỹ phẩm dịu nhẹ · 100% sản phẩm đạt kiểm duyệt INCI 4 trụ cột',
    address: '45 Phố Huế, Quận Hai Bà Trưng, Hà Nội (Địa chỉ minh họa)',
    phone: '1900 0001 (Số minh họa Demo)',
    hours: '08:30 – 21:00 (Thứ 2 – Chủ Nhật)',
    sponsor_code: 'LANHDA-DEMO',
    services: [
      'Dược sĩ soi bảng thành phần & rà soát chu trình chăm sóc da hiện tại',
      'Tư vấn làm sạch & dưỡng ẩm không gây bít tắc lỗ chân lông',
      'Hướng dẫn kết nối bác sĩ khi da có dấu hiệu kích ứng hoặc mụn nặng',
    ],
  },
]

const TRUST_POINTS = {
  clinic: [
    'Sàng lọc sơ bộ tình trạng mụn và cờ đỏ lâm sàng ngay trên website phòng khám',
    'Bác sĩ nhận trước Phiếu tóm tắt AI (khi người dùng đồng ý) giúp rút ngắn thời gian hỏi bệnh',
    'Tự động khóa gợi ý mỹ phẩm và ưu tiên đặt khám khi phát hiện ca nặng hoặc nghi corticoid',
    'Khung tư vấn nhúng chạy cô lập an toàn, không dùng cookie theo dõi bên thứ ba',
  ],
  pharmacy: [
    'Mọi sản phẩm chăm sóc không kê đơn giới thiệu đều đạt ≥ 80/100 qua Bộ kiểm duyệt 4 trụ cột',
    'Minh bạch thành phần, số công bố mỹ phẩm và không dùng ngôn từ quảng cáo thổi phồng',
    'Tự động cảnh báo người dùng đi khám bác sĩ da liễu khi phát hiện dấu hiệu vượt phạm vi chăm sóc không kê đơn',
    'Khách hàng được tặng mã tài trợ thêm 5 lượt quét AI trên tài khoản cá nhân AcneTrack',
  ],
}

function demoPartnerTitle(partner) {
  const name = partner?.name || 'Đối tác minh họa'
  return /\(demo\)/i.test(name) ? name : `${name} (Demo)`
}

function normalizePartnerList(raw) {
  const list = Array.isArray(raw) ? raw : Array.isArray(raw?.partners) ? raw.partners : []
  if (!list.length) return FALLBACK_PARTNERS
  return list.map((item) => {
    const fb = FALLBACK_PARTNERS.find((x) => x.id === item.id) || FALLBACK_PARTNERS[0]
    return {
      ...fb,
      ...item,
      services:
        Array.isArray(item.services) && item.services.length > 0
          ? item.services.map((s) => (typeof s === 'string' ? s : s.label || s.name || String(s)))
          : fb.services,
    }
  })
}

function initialPartnerId() {
  if (typeof window === 'undefined') return 'pk-minh-khang'
  const q = new URLSearchParams(window.location.search).get('partner')
  return q || 'pk-minh-khang'
}

export default function PartnerDemo() {
  const [partners, setPartners] = useState(FALLBACK_PARTNERS)
  const [partnerId, setPartnerId] = useState(initialPartnerId)

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/partners', { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!controller.signal.aborted && data) {
          const normalized = normalizePartnerList(data)
          setPartners(normalized)
          setPartnerId((cur) => (normalized.some((p) => p.id === cur) ? cur : normalized[0].id))
        }
      })
      .catch(() => {})
    return () => controller.abort()
  }, [])

  const active = partners.find((p) => p.id === partnerId) || partners[0]
  const isPharmacy = active.type === 'pharmacy'
  const points = isPharmacy ? TRUST_POINTS.pharmacy : TRUST_POINTS.clinic

  function switchPartner(nextId) {
    setPartnerId(nextId)
    if (typeof window !== 'undefined') {
      const nextUrl = `${window.location.pathname}?partner=${encodeURIComponent(nextId)}`
      window.history.replaceState(null, '', nextUrl)
    }
  }

  return (
    <div className={`pd-page${isPharmacy ? ' is-pharmacy' : ''}`}>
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
      <div className="pd-demo-bar">
        <div className="pd-demo-bar-inner">
          <div className="pd-demo-title">
            <span className="pd-demo-badge">Demo</span>
            <span>Trang minh họa website đối tác nhúng Widget AcneTrack (Demo)</span>
          </div>
          <div className="pd-demo-controls">
            <a className="pd-nav-link" href="/">
              <Home size={15} aria-hidden="true" />
              Trang cá nhân
            </a>
            <a className="pd-nav-link" href={`/partner?partner=${encodeURIComponent(active.id)}`}>
              <LayoutDashboard size={15} aria-hidden="true" />
              Cổng Đối tác B2B
            </a>
          </div>
        </div>
      </div>

      <header className="pd-switcher-bar">
        <div className="pd-switcher-inner">
          <div className="pd-switcher-tabs" role="group" aria-label="Chọn website đối tác minh họa">
            {partners.map((p) => (
              <button
                key={p.id}
                type="button"
                className="pd-switch-btn"
                aria-pressed={p.id === active.id}
                onClick={() => switchPartner(p.id)}
              >
                {p.type === 'pharmacy' ? (
                  <Building2 size={17} aria-hidden="true" />
                ) : (
                  <Stethoscope size={17} aria-hidden="true" />
                )}
                {demoPartnerTitle(p)}
              </button>
            ))}
          </div>
          <div className="pd-partner-contact">
            {active.phone && (
              <span>
                <Phone size={14} aria-hidden="true" />
                {active.phone}
              </span>
            )}
            {active.hours && (
              <span>
                <Clock size={14} aria-hidden="true" />
                {active.hours}
              </span>
            )}
          </div>
        </div>
      </header>

      <main id="main-content" tabIndex={-1} className="pd-main">
        <section className="pd-hero" aria-label="Giới thiệu đối tác và Widget nhúng sống">
          <div className="pd-hero-copy">
            <span className="pd-partner-pill">
              <ShieldCheck size={15} aria-hidden="true" />
              Đối tác minh họa (Demo) ·{' '}
              {isPharmacy ? 'Hệ thống Dược mỹ phẩm' : 'Phòng khám Da liễu'}
            </span>
            <h1>{demoPartnerTitle(active)}</h1>
            <p className="pd-hero-lead">{active.tagline}</p>

            {active.address && (
              <p className="pd-partner-contact pd-address-row">
                <span>
                  <MapPin size={15} aria-hidden="true" />
                  {active.address}
                </span>
              </p>
            )}

            <div className="pd-trust-grid">
              {points.map((text) => (
                <div className="pd-trust-item" key={text}>
                  <CheckCircle2 size={17} aria-hidden="true" />
                  <span>{text}</span>
                </div>
              ))}
            </div>

            <div className="pd-services-box">
              <h2>Dịch vụ nổi bật tại {demoPartnerTitle(active)}</h2>
              <ul className="pd-service-list">
                {active.services.map((srv) => (
                  <li key={srv}>
                    <Sparkles size={15} aria-hidden="true" />
                    <span>{srv}</span>
                  </li>
                ))}
              </ul>
            </div>

            {active.sponsor_code && (
              <div className="pd-sponsor-note">
                <span>
                  Mã đối tác tài trợ thêm <b>+5 lượt quét AI</b> cho tài khoản cá nhân:
                </span>
                <code translate="no">{active.sponsor_code}</code>
              </div>
            )}
          </div>

          <div className="pd-widget-shell">
            <div className="pd-widget-chrome">
              <span>
                <ShieldCheck size={15} aria-hidden="true" />
                Tiện ích tư vấn <span translate="no">AcneTrack</span> nhúng trực tiếp
              </span>
              <a
                href={`/embed?partner=${encodeURIComponent(active.id)}`}
                target="_blank"
                rel="noreferrer"
                className="pd-open-link"
              >
                Mở riêng
                <ExternalLink size={13} aria-hidden="true" />
              </a>
            </div>
            <iframe
              key={active.id}
              src={`/embed?partner=${encodeURIComponent(active.id)}`}
              title={`Tiện ích tư vấn AcneTrack — ${demoPartnerTitle(active)}`}
              allow="camera"
              className="pd-iframe"
            />
          </div>
        </section>

        <section className="pd-flow-band" aria-label="Kiểm chứng luồng khép kín B2B">
          <div>
            <h2>Kiểm chứng luồng đặt lịch khép kín theo thời gian thực</h2>
            <p>
              Sau khi quét ảnh mẫu và bấm Đặt lịch ngay trong khung Widget ở trên, mở Cổng Đối tác
              B2B để xem lịch hẹn cùng Phiếu tóm tắt AI xuất hiện ngay lập tức.
            </p>
          </div>
          <a className="primary" href={`/partner?partner=${encodeURIComponent(active.id)}`}>
            <LayoutDashboard size={18} aria-hidden="true" />
            Mở Cổng Đối tác B2B
          </a>
        </section>
      </main>
    </div>
  )
}
