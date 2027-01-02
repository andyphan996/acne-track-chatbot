import React, { useCallback, useEffect, useState } from 'react'
import {
  AlertTriangle,
  CalendarCheck2,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardCheck,
  Code2,
  Copy,
  ExternalLink,
  Gift,
  Home,
  LoaderCircle,
  Lock,
  Phone,
  RefreshCw,
  ShieldCheck,
  ShieldX,
  Sparkles,
  Ticket,
  XCircle,
} from 'lucide-react'
import VettingBadge from './VettingBadge'
import { ACNE_TYPE_LABELS, SEVERITY_LABELS } from './ResultDashboard'
import './partner.css'

const FALLBACK_PARTNERS = [
  {
    id: 'pk-minh-khang',
    name: 'Phòng khám Da liễu Minh Khang',
    display_name: 'Phòng khám Da liễu Minh Khang (Đối tác minh họa - Demo)',
    type: 'clinic',
    type_label: 'Phòng khám Da liễu',
    demo: true,
    demo_partner_key: 'demo-clinic-key',
    sponsor_code: 'MINHKHANG-DEMO',
    sponsor_extra_scans: 5,
  },
  {
    id: 'duoc-my-pham-lanh-da',
    name: 'Dược mỹ phẩm Lành Da',
    display_name: 'Dược mỹ phẩm Lành Da (Đối tác minh họa - Demo)',
    type: 'pharmacy',
    type_label: 'Nhà thuốc & Dược mỹ phẩm',
    demo: true,
    demo_partner_key: 'demo-brand-key',
    sponsor_code: 'LANHDA-DEMO',
    sponsor_extra_scans: 5,
  },
]

const STATUS_META = {
  moi: { label: 'Chờ xác nhận', cls: 'pp-status-moi' },
  da_xac_nhan: { label: 'Đã xác nhận', cls: 'pp-status-da_xac_nhan' },
  hoan_tat: { label: 'Hoàn tất', cls: 'pp-status-hoan_tat' },
  da_huy: { label: 'Đã hủy', cls: 'pp-status-da_huy' },
}

const CATEGORY_OPTIONS = [
  ['sua_rua_mat', 'Sữa rửa mặt'],
  ['sua_tam', 'Sữa tắm dịu nhẹ'],
  ['duong_am', 'Dưỡng ẩm không bít tắc'],
  ['chong_nang', 'Chống nắng không nhân mụn'],
  ['cham_mun_diu_nhe', 'Gel chấm dịu nhẹ'],
  ['khac', 'Sản phẩm khác'],
]

const CATEGORY_MAP = Object.fromEntries(CATEGORY_OPTIONS)

const EMPTY_VET_FORM = {
  name: '',
  brand: '',
  category: 'sua_rua_mat',
  price_hint: '',
  ingredients: '',
  claims: '',
  manufacturer: '',
  registration_number: '',
  cgmp_certified: true,
  packaging_complete: true,
}

const TABS = [
  ['bookings', 'Lịch hẹn từ Widget', CalendarCheck2],
  ['vetting', 'Kiểm duyệt SP 4 trụ cột', ShieldCheck],
  ['embed', 'Mã nhúng Widget', Code2],
  ['sponsor', 'Gói tài trợ & Phân tách B2B', Gift],
]

function initialPartnerId() {
  if (typeof window === 'undefined') return 'pk-minh-khang'
  return new URLSearchParams(window.location.search).get('partner') || 'pk-minh-khang'
}

function parseApiError(data) {
  const detail = data?.detail
  if (typeof detail === 'string') return detail
  if (detail?.message) return detail.message
  return 'Không xử lý được yêu cầu từ Cổng Đối tác.'
}

function formatTime(iso) {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function parseAiSummary(raw) {
  if (!raw) return null
  if (typeof raw === 'object') return raw
  if (typeof raw === 'string') {
    try {
      return JSON.parse(raw)
    } catch {
      return { summary: raw }
    }
  }
  return null
}

async function copyText(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text)
    return true
  }
  const el = document.createElement('textarea')
  el.value = text
  el.setAttribute('readonly', '')
  el.style.position = 'absolute'
  el.style.left = '-9999px'
  document.body.appendChild(el)
  el.select()
  const ok = document.execCommand('copy')
  document.body.removeChild(el)
  return ok
}

function demoPartnerTitle(partner) {
  const name = partner?.name || 'Đối tác minh họa'
  return /\(demo\)/i.test(name) ? name : `${name} (Demo)`
}

function AiSummaryDrawer({ summary, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen)
  const data = parseAiSummary(summary)
  if (!data) return null

  const severityKey = data.severity
  const severityLabel =
    data.severity_label ||
    (severityKey ? SEVERITY_LABELS[severityKey] || severityKey : 'Chưa phân độ')
  const totalLesions = data.total_lesions ?? data.active_lesions ?? data.lesion_count
  const darkSpots = data.dark_spots_count ?? data.dark_spots ?? data.dark_spot_count
  const topPossibilities = Array.isArray(data.top_possibilities) ? data.top_possibilities : []
  const topTypeKey = data.top_acne_type || data.primary_type
  const topTypeLabel = topTypeKey ? ACNE_TYPE_LABELS[topTypeKey] || topTypeKey : ''
  const warnings = Array.isArray(data.warnings) ? data.warnings.filter(Boolean) : []
  const hasRedFlag = Boolean(data.red_flag || data.locked || data.safety_locked)

  return (
    <div className="pp-ai-box">
      <button
        type="button"
        className="pp-ai-toggle"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '7px' }}>
          <ClipboardCheck size={16} aria-hidden="true" />
          Phiếu tóm tắt AI đính kèm (ẩn danh, không gửi ảnh gốc)
        </span>
        {open ? (
          <ChevronUp size={16} aria-hidden="true" />
        ) : (
          <ChevronDown size={16} aria-hidden="true" />
        )}
      </button>
      {open && (
        <div className="pp-ai-grid">
          {hasRedFlag && (
            <div className="pp-ai-alert">
              Cảnh báo ưu tiên khám bác sĩ:{' '}
              {data.lock_reason ||
                data.red_flag_label ||
                'Phát hiện cờ đỏ / ca cần bác sĩ đánh giá.'}
            </div>
          )}
          {totalLesions !== undefined && (
            <div className="pp-ai-item">
              <span>Mụn hoạt động</span>
              <strong className="tabular-nums">{totalLesions} tổn thương</strong>
            </div>
          )}
          {darkSpots !== undefined && (
            <div className="pp-ai-item">
              <span>Vết thâm sau mụn</span>
              <strong className="tabular-nums">{darkSpots} vết</strong>
            </div>
          )}
          <div className="pp-ai-item">
            <span>Mức độ ước tính</span>
            <strong>{severityLabel}</strong>
          </div>
          {topPossibilities.length > 0 ? (
            <div className="pp-ai-item">
              <span>Gợi ý phân biệt từ ảnh</span>
              <strong>
                {topPossibilities
                  .map((p) => `${p.name} ${Math.round(Number(p.prob || 0) * 100)}%`)
                  .join(' · ')}
              </strong>
            </div>
          ) : (
            topTypeLabel && (
              <div className="pp-ai-item">
                <span>Hướng phân biệt nổi bật</span>
                <strong>{topTypeLabel}</strong>
              </div>
            )
          )}
          {data.post_acne_breakdown && (
            <div className="pp-ai-item">
              <span>Tách thâm PIE / PIH</span>
              <strong>
                Đỏ PIE: {data.post_acne_breakdown.pie_red ?? 0} · Nâu PIH:{' '}
                {data.post_acne_breakdown.pih_brown ?? 0}
              </strong>
            </div>
          )}
          {warnings.length > 0 && (
            <div className="pp-ai-item" style={{ gridColumn: '1 / -1' }}>
              <span>Cảnh báo bổ sung</span>
              <strong>{warnings.join(' · ')}</strong>
            </div>
          )}
          {data.summary && (
            <div className="pp-ai-item" style={{ gridColumn: '1 / -1' }}>
              <span>Tóm tắt định hướng</span>
              <strong>{data.summary}</strong>
            </div>
          )}
          {data.disclaimer && (
            <div className="pp-ai-item" style={{ gridColumn: '1 / -1' }}>
              <span>Lưu ý y khoa</span>
              <small style={{ color: 'var(--muted)' }}>{data.disclaimer}</small>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function PartnerPortal() {
  const [partners, setPartners] = useState(FALLBACK_PARTNERS)
  const [partnerId, setPartnerId] = useState(initialPartnerId)
  const [tab, setTab] = useState('bookings')

  const [stats, setStats] = useState(null)
  const [bookings, setBookings] = useState([])
  const [products, setProducts] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [updatingBookingId, setUpdatingBookingId] = useState('')

  const [vetForm, setVetForm] = useState(EMPTY_VET_FORM)
  const [vetBusy, setVetBusy] = useState(false)
  const [vetError, setVetError] = useState('')
  const [latestVetted, setLatestVetted] = useState(null)

  const [copiedEmbed, setCopiedEmbed] = useState(false)
  const [copiedSponsor, setCopiedSponsor] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/partners', { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (controller.signal.aborted || !data) return
        const list = Array.isArray(data) ? data : Array.isArray(data.partners) ? data.partners : []
        if (list.length > 0) {
          setPartners(list)
          if (!list.some((p) => p.id === partnerId)) {
            setPartnerId(list[0].id)
          }
        }
      })
      .catch(() => {})
    return () => controller.abort()
  }, [])

  const activePartner = partners.find((p) => p.id === partnerId) || partners[0]

  const partnerFetch = useCallback(
    async (path, options = {}) => {
      const headers = new Headers(options.headers || {})
      if (activePartner?.demo_partner_key) {
        headers.set('X-Partner-Key', activePartner.demo_partner_key)
      }
      let res
      try {
        res = await fetch(path, { ...options, headers })
      } catch {
        throw new Error('Không thể kết nối máy chủ. Hãy kiểm tra mạng và thử lại.')
      }
      if (res.status === 204) return null
      const data = await res.json().catch(() => null)
      if (!res.ok || !data) {
        throw new Error(parseApiError(data))
      }
      return data
    },
    [activePartner?.demo_partner_key],
  )

  const loadPartnerData = useCallback(
    async (signal) => {
      if (!activePartner?.id) return
      setLoading(true)
      setError('')
      try {
        const pid = encodeURIComponent(activePartner.id)
        const [statsRes, bookingsRes, productsRes] = await Promise.all([
          partnerFetch(`/api/partner/${pid}/stats`, { signal }),
          partnerFetch(`/api/partner/${pid}/bookings`, { signal }),
          partnerFetch(`/api/partner/${pid}/products`, { signal }),
        ])
        if (signal?.aborted) return
        setStats(statsRes)
        setBookings(
          Array.isArray(bookingsRes)
            ? bookingsRes
            : Array.isArray(bookingsRes?.bookings)
              ? bookingsRes.bookings
              : [],
        )
        setProducts(
          Array.isArray(productsRes)
            ? productsRes
            : Array.isArray(productsRes?.products)
              ? productsRes.products
              : [],
        )
      } catch (err) {
        if (!signal?.aborted) setError(err.message)
      } finally {
        if (!signal?.aborted) setLoading(false)
      }
    },
    [activePartner?.id, partnerFetch],
  )

  useEffect(() => {
    const controller = new AbortController()
    setLatestVetted(null)
    setVetError('')
    loadPartnerData(controller.signal)
    return () => controller.abort()
  }, [loadPartnerData])

  function handlePartnerChange(nextId) {
    setPartnerId(nextId)
    if (typeof window !== 'undefined') {
      window.history.replaceState(
        null,
        '',
        `${window.location.pathname}?partner=${encodeURIComponent(nextId)}`,
      )
    }
  }

  async function updateBookingStatus(bookingId, status) {
    if (updatingBookingId) return
    setUpdatingBookingId(bookingId)
    setError('')
    try {
      const pid = encodeURIComponent(activePartner.id)
      const res = await partnerFetch(
        `/api/partner/${pid}/bookings/${encodeURIComponent(bookingId)}`,
        {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ status }),
        },
      )
      const updated = res?.booking || res
      setBookings((prev) =>
        prev.map((b) => (b.id === bookingId ? { ...b, ...updated, status } : b)),
      )
      const freshStats = await partnerFetch(`/api/partner/${pid}/stats`).catch(() => null)
      if (freshStats) setStats(freshStats)
    } catch (err) {
      setError(err.message)
    } finally {
      setUpdatingBookingId('')
    }
  }

  function fillCleanPreset() {
    setVetError('')
    setVetForm({
      name: 'Gel Rửa Mặt Dịu Nhẹ pH 5.5 Lành Da (Demo)',
      brand: activePartner.name || 'Dược mỹ phẩm Lành Da (Demo)',
      category: 'sua_rua_mat',
      price_hint: '245.000đ / 150ml (Minh họa)',
      ingredients:
        'Aqua, Glycerin, Cocamidopropyl Betaine, Niacinamide, Panthenol, Centella Asiatica Extract, Zinc PCA, Ceramide NP, Sodium Hyaluronate, Allantoin, Citric Acid',
      claims:
        'Làm sạch dịu nhẹ dầu thừa và bụi bẩn hằng ngày, giữ ẩm và hỗ trợ phục hồi hàng rào da dầu mụn, không gây khô căng.',
      manufacturer: 'Nhà máy Dược mỹ phẩm Minh Tâm — Chuẩn CGMP ASEAN / ISO 22716',
      registration_number: '001824/26/CBMP-HCM',
      cgmp_certified: true,
      packaging_complete: true,
    })
  }

  function fillQuackeryPreset() {
    setVetError('')
    setVetForm({
      name: 'Kem Sâm Siêu Trắng Trị Mụn Gia Truyền (Mẫu thử cảnh báo)',
      brand: 'Không rõ nguồn gốc (Demo)',
      category: 'cham_mun_diu_nhe',
      price_hint: '120.000đ (Minh họa)',
      ingredients:
        'Aqua, Paraffinum Liquidum, Clobetasol Propionate, Hydroquinone, Fragrance, Corticoid',
      claims:
        'Cam kết trị dứt điểm 100% mọi loại mụn, trắng bật tông sau 3 ngày, thuốc rượu tái tạo bong da cấp tốc, hết mụn vĩnh viễn không cần đi bác sĩ.',
      manufacturer: '',
      registration_number: '',
      cgmp_certified: false,
      packaging_complete: false,
    })
  }

  async function submitProductVetting(event) {
    event.preventDefault()
    if (vetBusy) return
    if (!vetForm.name.trim()) {
      setVetError('Vui lòng nhập tên sản phẩm trước khi kiểm duyệt.')
      return
    }
    setVetBusy(true)
    setVetError('')
    try {
      const pid = encodeURIComponent(activePartner.id)
      const packOk = Boolean(vetForm.packaging_complete)
      const payload = {
        name: vetForm.name.trim(),
        brand: vetForm.brand.trim(),
        category: vetForm.category,
        price_hint: vetForm.price_hint.trim(),
        ingredients: vetForm.ingredients.trim(),
        claims: vetForm.claims.trim(),
        manufacturer: vetForm.manufacturer.trim(),
        registration_number: vetForm.registration_number.trim(),
        cgmp_certified: Boolean(vetForm.cgmp_certified),
        packaging_complete: packOk,
        has_inci_label: packOk,
        has_expiry_lot: packOk,
        has_vn_sublabel: packOk,
        sealed_packaging: packOk,
      }
      const res = await partnerFetch(`/api/partner/${pid}/products/vet`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const savedProduct = res?.product || { ...payload, vetting: res?.vetting }
      const finalVetting = savedProduct?.vetting || res?.vetting
      setLatestVetted({ ...savedProduct, vetting: finalVetting })
      const [freshProducts, freshStats] = await Promise.all([
        partnerFetch(`/api/partner/${pid}/products`).catch(() => null),
        partnerFetch(`/api/partner/${pid}/stats`).catch(() => null),
      ])
      if (freshProducts) {
        setProducts(
          Array.isArray(freshProducts)
            ? freshProducts
            : Array.isArray(freshProducts.products)
              ? freshProducts.products
              : [],
        )
      }
      if (freshStats) setStats(freshStats)
    } catch (err) {
      setVetError(err.message)
    } finally {
      setVetBusy(false)
    }
  }

  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'http://127.0.0.1:8000'
  const embedSnippet = `<iframe\n  src="${origin}/embed?partner=${encodeURIComponent(activePartner.id)}"\n  title="AcneTrack Widget - ${activePartner.name}"\n  allow="camera"\n  width="100%"\n  height="760"\n  style="border: 0; border-radius: 16px; max-width: 560px;"\n></iframe>`

  const sponsorCode = stats?.sponsor_code || activePartner.sponsor_code || 'MINHKHANG-DEMO'

  async function handleCopyEmbed() {
    try {
      await copyText(embedSnippet)
      setCopiedEmbed(true)
      setTimeout(() => setCopiedEmbed(false), 2600)
    } catch {
      setError(
        'Trình duyệt không cho sao chép tự động. Bạn có thể bôi đen mã nhúng và nhấn Ctrl+C.',
      )
    }
  }

  async function handleCopySponsor() {
    try {
      await copyText(sponsorCode)
      setCopiedSponsor(true)
      setTimeout(() => setCopiedSponsor(false), 2600)
    } catch {
      setError('Không thể sao chép tự động mã tài trợ.')
    }
  }

  return (
    <div className="pp-page">
      <header className="pp-header">
        <div className="pp-header-inner">
          <div className="pp-brand-block">
            <img src="/mark.svg" width="34" height="34" alt="" />
            <div>
              <div className="pp-brand-title">AcneTrack · Cổng Đối tác B2B</div>
              <div className="pp-brand-sub">
                <span>Quản trị lịch hẹn, kiểm duyệt SP 4 trụ cột &amp; Widget nhúng</span>
                <span className="ew-demo-pill">Đối tác minh họa (Demo)</span>
              </div>
            </div>
          </div>

          <div className="pp-header-right">
            <select
              aria-label="Chọn đối tác minh họa"
              className="pp-partner-select"
              value={activePartner.id}
              onChange={(e) => handlePartnerChange(e.target.value)}
            >
              {partners.map((p) => (
                <option key={p.id} value={p.id}>
                  {demoPartnerTitle(p)}
                </option>
              ))}
            </select>

            <nav className="pp-quick-links" aria-label="Chuyển nhanh cổng AcneTrack">
              <a href="/">
                <Home size={15} aria-hidden="true" />
                Cổng B2C
              </a>
              <a href={`/partner-demo?partner=${encodeURIComponent(activePartner.id)}`}>
                <ExternalLink size={15} aria-hidden="true" />
                Website đối tác mẫu
              </a>
            </nav>
          </div>
        </div>
      </header>

      <main className="pp-main">
        {error && (
          <p className="error" role="alert" style={{ margin: 0 }}>
            {error}
          </p>
        )}

        <section className="pp-kpis" aria-label="Chỉ số tổng quan đối tác">
          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>Lượt đặt lịch</span>
              <CalendarCheck2 size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-val tabular-nums">{stats?.total_bookings ?? 0}</strong>
            <small>
              {stats?.bookings_with_ai_summary ?? 0} kèm Phiếu AI · {stats?.embed_scans ?? 0} quét
              widget
            </small>
          </div>

          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>Lịch chờ xác nhận</span>
              <AlertTriangle size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-val tabular-nums">{stats?.pending_bookings ?? 0}</strong>
            <small>
              {stats?.confirmed_bookings ?? 0} đã xác nhận · {stats?.completed_bookings ?? 0} hoàn
              tất
            </small>
          </div>

          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>SP đạt kiểm duyệt</span>
              <ShieldCheck size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-val tabular-nums">
              {stats?.approved_products ?? 0}/{stats?.total_products ?? 0}
            </strong>
            <small>
              {stats?.warning_products ?? 0} cảnh báo · {stats?.rejected_products ?? 0} từ chối
            </small>
          </div>

          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>Mã tài trợ lượt</span>
              <Ticket size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-code">{sponsorCode}</strong>
            <small>
              Đã quy đổi {stats?.sponsor_redemptions ?? 0} lần (+
              {activePartner.sponsor_extra_scans || 5} lượt B2C/mã)
            </small>
          </div>
        </section>

        <div className="pp-tabs" role="tablist" aria-label="Phân khu Cổng Đối tác">
          {TABS.map(([key, label, Icon]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={tab === key}
              className="pp-tab"
              onClick={() => setTab(key)}
            >
              <Icon size={17} aria-hidden="true" />
              {label}
            </button>
          ))}
        </div>

        {tab === 'bookings' && (
          <section className="pp-panel" aria-label="Danh sách lịch hẹn từ Widget">
            <div className="pp-panel-head">
              <div>
                <h2>Lịch hẹn khách hàng ({bookings.length})</h2>
                <p>
                  Lịch hẹn đặt từ Widget nhúng và Cổng B2C đổ trực tiếp về{' '}
                  <b>{demoPartnerTitle(activePartner)}</b> theo thời gian thực.
                </p>
              </div>
              <button
                type="button"
                className="secondary"
                disabled={loading}
                onClick={() => loadPartnerData()}
              >
                <RefreshCw size={16} aria-hidden="true" />
                Làm mới
              </button>
            </div>

            {loading ? (
              <p className="busy" role="status">
                <LoaderCircle size={18} aria-hidden="true" />
                Đang tải danh sách lịch hẹn…
              </p>
            ) : bookings.length === 0 ? (
              <div className="empty" style={{ padding: '28px 16px' }}>
                <p>
                  Chưa có lịch hẹn nào cho đối tác này. Hãy thử đặt lịch từ{' '}
                  <a
                    href={`/partner-demo?partner=${encodeURIComponent(activePartner.id)}`}
                    style={{
                      color: 'var(--primary)',
                      fontWeight: 700,
                      textDecoration: 'underline',
                    }}
                  >
                    Website đối tác mẫu (/partner-demo)
                  </a>
                  .
                </p>
              </div>
            ) : (
              <div className="pp-booking-list">
                {bookings.map((b, idx) => {
                  const st = STATUS_META[b.status] || STATUS_META.moi
                  const busyRow = updatingBookingId === b.id
                  return (
                    <article className="pp-booking-card" key={b.id}>
                      <div className="pp-booking-top">
                        <div className="pp-booking-who">
                          <h3>
                            {b.patient_name}{' '}
                            <span
                              style={{ fontWeight: 600, color: 'var(--muted)', fontSize: '13px' }}
                            >
                              ({b.id})
                            </span>
                          </h3>
                          <div className="pp-booking-meta">
                            <span>
                              <Phone size={14} aria-hidden="true" />
                              {b.contact}
                            </span>
                            <span>{b.service}</span>
                            <span>Khung giờ: {b.slot}</span>
                            {b.created && <span>Tạo lúc: {formatTime(b.created)}</span>}
                          </div>
                        </div>
                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: '8px',
                            flexWrap: 'wrap',
                          }}
                        >
                          <span className="pp-source-tag">
                            {b.source === 'embed' ? 'Từ Widget nhúng' : 'Từ Cổng B2C'}
                          </span>
                          <span className={`pp-status-pill ${st.cls}`}>{st.label}</span>
                        </div>
                      </div>

                      {b.note && (
                        <p style={{ fontSize: '13.5px', color: 'var(--muted)' }}>
                          <b>Ghi chú khách hàng:</b> {b.note}
                        </p>
                      )}

                      {b.ai_summary && (
                        <AiSummaryDrawer summary={b.ai_summary} defaultOpen={idx === 0} />
                      )}

                      <div className="pp-booking-actions">
                        <button
                          type="button"
                          className="pp-act-btn is-confirm"
                          disabled={busyRow || b.status === 'da_xac_nhan'}
                          onClick={() => updateBookingStatus(b.id, 'da_xac_nhan')}
                        >
                          <Check size={15} aria-hidden="true" />
                          Xác nhận
                        </button>
                        <button
                          type="button"
                          className="pp-act-btn"
                          disabled={busyRow || b.status === 'hoan_tat'}
                          onClick={() => updateBookingStatus(b.id, 'hoan_tat')}
                        >
                          <CheckCircle2 size={15} aria-hidden="true" />
                          Hoàn tất
                        </button>
                        <button
                          type="button"
                          className="pp-act-btn is-cancel"
                          disabled={busyRow || b.status === 'da_huy'}
                          onClick={() => updateBookingStatus(b.id, 'da_huy')}
                        >
                          <XCircle size={15} aria-hidden="true" />
                          Hủy
                        </button>
                      </div>
                    </article>
                  )
                })}
              </div>
            )}
          </section>
        )}

        {tab === 'vetting' && (
          <section className="pp-panel" aria-label="Kiểm duyệt sản phẩm 4 trụ cột">
            <div className="pp-panel-head">
              <div>
                <h2>Nộp &amp; Kiểm duyệt sản phẩm 4 trụ cột chống &ldquo;lang băm&rdquo;</h2>
                <p>
                  Mọi sản phẩm đối tác phải đạt từ 80/100 điểm và không vi phạm chất cấm / quảng cáo
                  thổi phồng mới được hiển thị trên AcneTrack.
                </p>
              </div>
              <span className="ew-demo-pill">Sản phẩm minh họa (Demo)</span>
            </div>

            <div className="pp-vet-layout">
              <div style={{ display: 'grid', gap: '14px' }}>
                <div className="pp-preset-row">
                  <button type="button" className="secondary" onClick={fillCleanPreset}>
                    <Sparkles size={16} aria-hidden="true" />
                    Điền mẫu SP đạt chuẩn
                  </button>
                  <button type="button" className="pp-preset-danger" onClick={fillQuackeryPreset}>
                    <ShieldX size={16} aria-hidden="true" />
                    Điền mẫu SP nghi kem trộn / lang băm
                  </button>
                </div>

                <form className="pp-vet-form" onSubmit={submitProductVetting}>
                  <div className="ew-row-2">
                    <label className="ew-field">
                      Tên sản phẩm
                      <input
                        type="text"
                        required
                        placeholder="Ví dụ: Gel rửa mặt dịu nhẹ pH 5.5"
                        value={vetForm.name}
                        onChange={(e) => setVetForm((f) => ({ ...f, name: e.target.value }))}
                      />
                    </label>
                    <label className="ew-field">
                      Danh mục
                      <select
                        value={vetForm.category}
                        onChange={(e) => setVetForm((f) => ({ ...f, category: e.target.value }))}
                      >
                        {CATEGORY_OPTIONS.map(([val, lbl]) => (
                          <option key={val} value={val}>
                            {lbl}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <div className="ew-row-2">
                    <label className="ew-field">
                      Thương hiệu
                      <input
                        type="text"
                        placeholder="Tên thương hiệu"
                        value={vetForm.brand}
                        onChange={(e) => setVetForm((f) => ({ ...f, brand: e.target.value }))}
                      />
                    </label>
                    <label className="ew-field">
                      Giá tham khảo
                      <input
                        type="text"
                        placeholder="245.000đ / 150ml"
                        value={vetForm.price_hint}
                        onChange={(e) => setVetForm((f) => ({ ...f, price_hint: e.target.value }))}
                      />
                    </label>
                  </div>

                  <label className="ew-field">
                    Bảng thành phần INCI
                    <textarea
                      rows={3}
                      placeholder="Aqua, Glycerin, Niacinamide, Panthenol…"
                      value={vetForm.ingredients}
                      onChange={(e) => setVetForm((f) => ({ ...f, ingredients: e.target.value }))}
                    />
                  </label>

                  <label className="ew-field">
                    Mô tả công dụng &amp; nội dung quảng cáo
                    <textarea
                      rows={3}
                      placeholder="Mô tả trung thực công dụng chăm sóc da…"
                      value={vetForm.claims}
                      onChange={(e) => setVetForm((f) => ({ ...f, claims: e.target.value }))}
                    />
                  </label>

                  <div className="ew-row-2">
                    <label className="ew-field">
                      Nhà sản xuất / Tiêu chuẩn
                      <input
                        type="text"
                        placeholder="Nhà máy đạt chuẩn CGMP / ISO 22716"
                        value={vetForm.manufacturer}
                        onChange={(e) =>
                          setVetForm((f) => ({ ...f, manufacturer: e.target.value }))
                        }
                      />
                    </label>
                    <label className="ew-field">
                      Số công bố mỹ phẩm (Cục QLD / Sở Y tế)
                      <input
                        type="text"
                        placeholder="001824/26/CBMP-HCM"
                        value={vetForm.registration_number}
                        onChange={(e) =>
                          setVetForm((f) => ({ ...f, registration_number: e.target.value }))
                        }
                      />
                    </label>
                  </div>

                  <label className="ew-consent">
                    <input
                      type="checkbox"
                      checked={vetForm.cgmp_certified}
                      onChange={(e) =>
                        setVetForm((f) => ({ ...f, cgmp_certified: e.target.checked }))
                      }
                    />
                    <span>Cơ sở sản xuất có chứng nhận CGMP ASEAN hoặc ISO 22716.</span>
                  </label>

                  <label className="ew-consent">
                    <input
                      type="checkbox"
                      checked={vetForm.packaging_complete}
                      onChange={(e) =>
                        setVetForm((f) => ({ ...f, packaging_complete: e.target.checked }))
                      }
                    />
                    <span>
                      Bao bì niêm phong kín, đầy đủ bảng INCI, số lô, hạn dùng và nhãn phụ tiếng
                      Việt.
                    </span>
                  </label>

                  {vetError && (
                    <p className="error" role="alert" style={{ margin: 0 }}>
                      {vetError}
                    </p>
                  )}

                  <button type="submit" className="primary" disabled={vetBusy}>
                    <ShieldCheck size={18} aria-hidden="true" />
                    {vetBusy ? 'Đang chấm điểm 4 trụ cột…' : 'Chấm điểm kiểm duyệt 4 trụ cột'}
                  </button>
                </form>
              </div>

              <div className="pp-vet-result" aria-live="polite">
                <h3 style={{ fontSize: '16px', fontWeight: 800 }}>Kết quả kiểm duyệt trực tiếp</h3>
                {latestVetted?.vetting ? (
                  <>
                    <div style={{ fontSize: '14.5px', fontWeight: 750 }}>{latestVetted.name}</div>
                    <VettingBadge
                      key={latestVetted.id || latestVetted.name}
                      vetting={latestVetted.vetting}
                      compact={false}
                      expandable={true}
                      defaultExpanded={true}
                    />
                  </>
                ) : (
                  <p className="ew-hint">
                    Chọn 1 trong 2 nút điền mẫu nhanh bên cạnh rồi bấm{' '}
                    <b>Chấm điểm kiểm duyệt 4 trụ cột</b> để kiểm chứng động cơ chống chất cấm và
                    quảng cáo &ldquo;lang băm&rdquo; trực tiếp.
                  </p>
                )}
              </div>
            </div>

            <div
              style={{
                borderTop: '1px solid var(--line)',
                paddingTop: '18px',
                display: 'grid',
                gap: '12px',
              }}
            >
              <h3 style={{ fontSize: '17px', fontWeight: 800 }}>
                Danh mục sản phẩm của {activePartner.name} ({products.length})
              </h3>
              <div className="pp-prod-grid">
                {products.map((item) => (
                  <article className="pp-prod-item" key={item.id || item.name}>
                    <div className="ew-prod-top">
                      <h3>{item.name}</h3>
                      <span className="ew-demo-pill">Sản phẩm minh họa (Demo)</span>
                    </div>
                    <div className="ew-prod-meta">
                      <span>
                        {item.category_label || CATEGORY_MAP[item.category] || item.category}
                      </span>
                      {item.price_hint && <span>{item.price_hint}</span>}
                      <span>
                        {item.origin === 'submitted' ? 'Vừa nộp kiểm duyệt' : 'Danh mục mẫu'}
                      </span>
                    </div>
                    {item.vetting && (
                      <VettingBadge vetting={item.vetting} compact={true} expandable={true} />
                    )}
                  </article>
                ))}
              </div>
            </div>
          </section>
        )}

        {tab === 'embed' && (
          <section className="pp-panel" aria-label="Mã nhúng Widget AcneTrack">
            <div className="pp-panel-head">
              <div>
                <h2>Mã nhúng Widget lên website đối tác</h2>
                <p>
                  Dán đoạn mã iframe sau vào trang đặt lịch hoặc trang tư vấn mụn của{' '}
                  <b>{demoPartnerTitle(activePartner)}</b>.
                </p>
              </div>
            </div>

            <pre className="pp-code-box">
              <code>{embedSnippet}</code>
            </pre>

            <div className="pp-embed-actions">
              <button type="button" className="primary" onClick={handleCopyEmbed}>
                {copiedEmbed ? (
                  <>
                    <Check size={18} aria-hidden="true" />
                    Đã sao chép mã nhúng
                  </>
                ) : (
                  <>
                    <Copy size={18} aria-hidden="true" />
                    Sao chép mã nhúng
                  </>
                )}
              </button>
              <a
                className="secondary"
                href={`/partner-demo?partner=${encodeURIComponent(activePartner.id)}`}
              >
                <ExternalLink size={17} aria-hidden="true" />
                Mở Website đối tác mẫu (/partner-demo)
              </a>
            </div>

            {copiedEmbed && (
              <p className="quota-ok" role="status">
                Đã sao chép mã nhúng iframe vào khay nhớ tạm.
              </p>
            )}

            <div className="pp-security-grid">
              <div className="pp-sec-card">
                <strong>
                  <Lock size={15} aria-hidden="true" />
                  Cô lập khung nhúng CSP
                </strong>
                <span>
                  Cổng B2C giữ nguyên X-Frame-Options: DENY; chỉ tuyến /embed mở frame-ancestors cho
                  tên miền đã cấp phép của đối tác.
                </span>
              </div>
              <div className="pp-sec-card">
                <strong>
                  <ShieldCheck size={15} aria-hidden="true" />
                  Không dùng cookie bên thứ ba
                </strong>
                <span>
                  Widget xác thực bằng token ký HMAC qua header X-Embed-Session lưu trong
                  sessionStorage, chạy mượt trên Safari và Chrome.
                </span>
              </div>
              <div className="pp-sec-card">
                <strong>
                  <CalendarCheck2 size={15} aria-hidden="true" />
                  Giữ nguyên Khóa An toàn Y khoa
                </strong>
                <span>
                  Mọi ca có cờ đỏ hoặc mức độ nặng trong Widget vẫn tự động ẩn mỹ phẩm và ưu tiên
                  đặt lịch bác sĩ.
                </span>
              </div>
            </div>
          </section>
        )}

        {tab === 'sponsor' && (
          <section className="pp-panel" aria-label="Gói tài trợ lượt quét và phân tách B2B">
            <div className="pp-panel-head">
              <div>
                <h2>Gói tài trợ lượt quét &amp; Mô hình phân tách B2B</h2>
                <p>
                  Đối tác tài trợ mở rộng lượt phân tích AI miễn phí cho cộng đồng B2C mà không ảnh
                  hưởng đến tính trung lập y khoa.
                </p>
              </div>
            </div>

            <div className="pp-sponsor-hero">
              <div style={{ display: 'grid', gap: '6px' }}>
                <span style={{ fontSize: '13px', fontWeight: 700, color: 'var(--muted)' }}>
                  Mã tài trợ của {demoPartnerTitle(activePartner)}
                </span>
                <div className="pp-sponsor-code-lg">{sponsorCode}</div>
                <span style={{ fontSize: '13.5px' }}>
                  Mỗi lần nhập trên Cổng B2C cộng thêm{' '}
                  <b>+{activePartner.sponsor_extra_scans || 5} lượt phân tích ảnh AI</b> · Đã quy
                  đổi: <b className="tabular-nums">{stats?.sponsor_redemptions ?? 0} lượt</b>.
                </span>
              </div>
              <button type="button" className="primary" onClick={handleCopySponsor}>
                {copiedSponsor ? (
                  <>
                    <Check size={17} aria-hidden="true" />
                    Đã sao chép mã
                  </>
                ) : (
                  <>
                    <Copy size={17} aria-hidden="true" />
                    Sao chép mã tài trợ
                  </>
                )}
              </button>
            </div>

            {copiedSponsor && (
              <p className="quota-ok" role="status">
                Đã sao chép mã {sponsorCode}. Bạn có thể thử nhập tại nút hạn mức trên Cổng B2C.
              </p>
            )}

            <div className="pp-model-grid">
              <article className="pp-model-card">
                <h3>1. Cổng B2C dễ tiếp cận</h3>
                <p>
                  Người dùng cá nhân có sẵn 3 lượt phân tích ảnh da AI mỗi tuần. Riêng tab Soi sản
                  phẩm &amp; Lá chắn chống Kem Trộn (#shield), theo dõi lịch sử và xuất PDF luôn
                  miễn phí 100%.
                </p>
              </article>
              <article className="pp-model-card">
                <h3>2. Tài trợ lượt qua B2B</h3>
                <p>
                  Phòng khám da liễu và hãng dược mỹ phẩm đạt chuẩn trả phí nhúng Widget &amp; tài
                  trợ mã mở khóa thêm lượt quét cho bệnh nhân/khách hàng của mình.
                </p>
              </article>
              <article className="pp-model-card">
                <h3>3. Ranh giới an toàn tuyệt đối</h3>
                <p>
                  Không bán vị trí ưu tiên khi phát hiện cờ đỏ lâm sàng. Sản phẩm đối tác bắt buộc
                  vượt qua 4 trụ cột kiểm duyệt (≥ 80 điểm, không Hard-Fail) mới được gợi ý.
                </p>
              </article>
            </div>
          </section>
        )}
      </main>
    </div>
  )
}
