import React, { useCallback, useEffect, useRef, useState } from 'react'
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
  KeyRound,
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

const VALID_TABS = new Set(TABS.map(([key]) => key))

const VALIDATION_FIELD_LABELS = {
  name: 'Tên sản phẩm',
  status: 'Trạng thái',
  category: 'Danh mục',
  ingredients: 'Bảng thành phần',
  claims: 'Mô tả công dụng',
}

function initialPartnerId() {
  if (typeof window === 'undefined') return 'pk-minh-khang'
  return new URLSearchParams(window.location.search).get('partner') || 'pk-minh-khang'
}

function initialTab() {
  if (typeof window === 'undefined') return 'bookings'
  const raw = new URLSearchParams(window.location.search).get('tab')
  return raw && VALID_TABS.has(raw) ? raw : 'bookings'
}

export function parseApiError(data) {
  const detail = data?.detail
  if (typeof detail === 'string' && detail.trim()) return detail
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (typeof item === 'string') return item.trim()
        if (!item || typeof item !== 'object') return ''
        const msg = String(item.msg || item.message || '').trim()
        if (!msg) return ''
        const loc = Array.isArray(item.loc) ? item.loc.at(-1) : ''
        const label = loc && VALIDATION_FIELD_LABELS[loc] ? `${VALIDATION_FIELD_LABELS[loc]}: ` : ''
        return `${label}${msg}`
      })
      .filter(Boolean)
    if (parts.length > 0) return parts.join(' · ')
  }
  if (detail?.message) return detail.message
  return 'Không xử lý được yêu cầu từ Cổng Đối tác.'
}

function safeSessionGet(key) {
  try {
    return window.sessionStorage.getItem(key) || ''
  } catch {
    return ''
  }
}

function safeSessionSet(key, value) {
  try {
    if (value) window.sessionStorage.setItem(key, value)
    else window.sessionStorage.removeItem(key)
  } catch {
    // Ignore storage restriction.
  }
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

export function parseAiSummary(raw) {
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

export function AiSummaryDrawer({ summary, defaultOpen = false }) {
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
  const topTypeKey = data.top_acne_type || data.top_type || data.primary_type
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
        <span className="pp-ai-title">
          <ClipboardCheck size={16} aria-hidden="true" />
          <span>Phiếu tóm tắt AI đính kèm (ẩn danh, không gửi ảnh gốc)</span>
          {data.demo ? <span className="ew-demo-pill">Dữ liệu minh họa (Demo)</span> : null}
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
            <div className="pp-ai-item pp-ai-item-wide">
              <span>Cảnh báo bổ sung</span>
              <strong>{warnings.join(' · ')}</strong>
            </div>
          )}
          {data.summary && (
            <div className="pp-ai-item pp-ai-item-wide">
              <span>Tóm tắt định hướng</span>
              <strong>{data.summary}</strong>
            </div>
          )}
          {data.disclaimer && (
            <div className="pp-ai-item pp-ai-item-wide">
              <span>Lưu ý y khoa</span>
              <small className="pp-ai-disclaimer">{data.disclaimer}</small>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function PartnerPortal() {
  const [partners, setPartners] = useState(FALLBACK_PARTNERS)
  const [partnersLoaded, setPartnersLoaded] = useState(false)
  const [partnerId, setPartnerId] = useState(initialPartnerId)
  const [tab, setTab] = useState(initialTab)
  const [customKeys, setCustomKeys] = useState({})
  const [keyDraft, setKeyDraft] = useState('')
  const [authError, setAuthError] = useState('')

  const [stats, setStats] = useState(null)
  const [bookings, setBookings] = useState([])
  const [products, setProducts] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [updatingBookingId, setUpdatingBookingId] = useState('')
  const [confirmCancelId, setConfirmCancelId] = useState('')
  const [actionNotice, setActionNotice] = useState('')

  const [vetForm, setVetForm] = useState(EMPTY_VET_FORM)
  const [vetBusy, setVetBusy] = useState(false)
  const [vetError, setVetError] = useState('')
  const [vetNotice, setVetNotice] = useState('')
  const [latestVetted, setLatestVetted] = useState(null)

  const [copiedEmbed, setCopiedEmbed] = useState(false)
  const [copiedSponsor, setCopiedSponsor] = useState(false)

  const tabRefs = useRef({})
  const partnerSeqRef = useRef(0)
  const copyEmbedTimerRef = useRef(null)
  const copySponsorTimerRef = useRef(null)

  useEffect(() => {
    return () => {
      partnerSeqRef.current++
      if (copyEmbedTimerRef.current) clearTimeout(copyEmbedTimerRef.current)
      if (copySponsorTimerRef.current) clearTimeout(copySponsorTimerRef.current)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/partners', { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (controller.signal.aborted) return
        if (data) {
          const list = Array.isArray(data)
            ? data
            : Array.isArray(data.partners)
              ? data.partners
              : []
          if (list.length > 0) {
            setPartners(list)
            setPartnerId((cur) => (list.some((p) => p.id === cur) ? cur : list[0].id))
          }
        }
        setPartnersLoaded(true)
      })
      .catch(() => {
        if (!controller.signal.aborted) setPartnersLoaded(true)
      })
    return () => controller.abort()
  }, [])

  const activePartner = partners.find((p) => p.id === partnerId) || partners[0]
  const storedKey =
    customKeys[activePartner?.id] || safeSessionGet(`acne_partner_key:${activePartner?.id || ''}`)
  const effectiveKey = activePartner?.demo_partner_key || storedKey || ''
  const needsManualKey = partnersLoaded && !effectiveKey

  const partnerFetch = useCallback(
    async (path, options = {}) => {
      const headers = new Headers(options.headers || {})
      if (effectiveKey) {
        headers.set('X-Partner-Key', effectiveKey)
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
        const err = new Error(parseApiError(data))
        err.status = res.status
        throw err
      }
      return data
    },
    [effectiveKey],
  )

  const loadPartnerData = useCallback(
    async (signal) => {
      if (!activePartner?.id || !partnersLoaded) return
      if (!effectiveKey) {
        setLoading(false)
        setStats(null)
        setBookings([])
        setProducts([])
        return
      }
      setLoading(true)
      setError('')
      setAuthError('')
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
        if (signal?.aborted) return
        if (err.status === 401 && !activePartner.demo_partner_key) {
          safeSessionSet(`acne_partner_key:${activePartner.id}`, '')
          setCustomKeys((prev) => {
            const next = { ...prev }
            delete next[activePartner.id]
            return next
          })
          setAuthError(err.message || 'Khóa xác thực đối tác chưa đúng. Vui lòng kiểm tra lại.')
        } else {
          setError(err.message)
        }
      } finally {
        if (!signal?.aborted) setLoading(false)
      }
    },
    [
      activePartner?.id,
      activePartner?.demo_partner_key,
      partnersLoaded,
      effectiveKey,
      partnerFetch,
    ],
  )

  useEffect(() => {
    const controller = new AbortController()
    partnerSeqRef.current++
    setLatestVetted(null)
    setVetError('')
    setVetNotice('')
    setConfirmCancelId('')
    setActionNotice('')
    setKeyDraft('')
    loadPartnerData(controller.signal)
    return () => controller.abort()
  }, [loadPartnerData])

  function syncUrl(nextPartnerId, nextTab) {
    if (typeof window === 'undefined') return
    const params = new URLSearchParams()
    params.set('partner', nextPartnerId)
    if (nextTab && nextTab !== 'bookings') params.set('tab', nextTab)
    window.history.replaceState(null, '', `${window.location.pathname}?${params.toString()}`)
  }

  function handlePartnerChange(nextId) {
    setPartnerId(nextId)
    syncUrl(nextId, tab)
  }

  function handleTabChange(nextTab) {
    setTab(nextTab)
    syncUrl(activePartner.id, nextTab)
  }

  function handleTabKeyDown(event) {
    const keys = TABS.map(([k]) => k)
    const idx = keys.indexOf(tab)
    let nextKey = null
    if (event.key === 'ArrowRight') {
      nextKey = keys[(idx + 1) % keys.length]
    } else if (event.key === 'ArrowLeft') {
      nextKey = keys[(idx - 1 + keys.length) % keys.length]
    } else if (event.key === 'Home') {
      nextKey = keys[0]
    } else if (event.key === 'End') {
      nextKey = keys.at(-1)
    }
    if (nextKey) {
      event.preventDefault()
      handleTabChange(nextKey)
      tabRefs.current[nextKey]?.focus()
    }
  }

  function handleManualKeySubmit(event) {
    event.preventDefault()
    const clean = keyDraft.trim()
    if (!clean) return
    safeSessionSet(`acne_partner_key:${activePartner.id}`, clean)
    setCustomKeys((prev) => ({ ...prev, [activePartner.id]: clean }))
    setAuthError('')
    setKeyDraft('')
  }

  function clearManualKey() {
    safeSessionSet(`acne_partner_key:${activePartner.id}`, '')
    setCustomKeys((prev) => {
      const next = { ...prev }
      delete next[activePartner.id]
      return next
    })
    setStats(null)
    setBookings([])
    setProducts([])
    setError('')
  }

  async function updateBookingStatus(bookingId, status) {
    if (updatingBookingId) return
    const seq = partnerSeqRef.current
    setUpdatingBookingId(bookingId)
    setConfirmCancelId('')
    setError('')
    setActionNotice('')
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
      if (seq !== partnerSeqRef.current) return
      const updated = res?.booking || res
      setBookings((prev) =>
        prev.map((b) => (b.id === bookingId ? { ...b, ...updated, status } : b)),
      )
      setActionNotice(
        `Đã cập nhật lịch hẹn ${bookingId} sang trạng thái “${STATUS_META[status]?.label || status}”.`,
      )
      const freshStats = await partnerFetch(`/api/partner/${pid}/stats`).catch(() => null)
      if (freshStats && seq === partnerSeqRef.current) setStats(freshStats)
    } catch (err) {
      if (seq === partnerSeqRef.current) setError(err.message)
    } finally {
      if (seq === partnerSeqRef.current) setUpdatingBookingId('')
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
    if (vetForm.name.trim().length < 2) {
      setVetError('Vui lòng nhập tên sản phẩm (tối thiểu 2 ký tự) trước khi kiểm duyệt.')
      return
    }
    const seq = partnerSeqRef.current
    setVetBusy(true)
    setVetError('')
    setVetNotice('')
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
      if (seq !== partnerSeqRef.current) return
      const savedProduct = res?.product || { ...payload, vetting: res?.vetting }
      const finalVetting = savedProduct?.vetting || res?.vetting
      setLatestVetted({ ...savedProduct, vetting: finalVetting })
      setVetNotice(
        `Đã chấm điểm “${savedProduct.name || payload.name}”: ${Math.round(Number(finalVetting?.score ?? 0))}/100 điểm (${finalVetting?.status_label || finalVetting?.status || 'hoàn tất'}).`,
      )
      const [freshProducts, freshStats] = await Promise.all([
        partnerFetch(`/api/partner/${pid}/products`).catch(() => null),
        partnerFetch(`/api/partner/${pid}/stats`).catch(() => null),
      ])
      if (seq !== partnerSeqRef.current) return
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
      if (seq === partnerSeqRef.current) setVetError(err.message)
    } finally {
      if (seq === partnerSeqRef.current) setVetBusy(false)
    }
  }

  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'http://127.0.0.1:8000'
  const embedSnippet = `<iframe\n  src="${origin}/embed?partner=${encodeURIComponent(activePartner.id)}"\n  title="Tiện ích tư vấn AcneTrack - ${activePartner.name}"\n  allow="camera"\n  width="100%"\n  height="760"\n  style="border: 0; border-radius: 16px; max-width: 560px;"\n></iframe>`

  const sponsorCode = stats?.sponsor_code || activePartner.sponsor_code || 'MINHKHANG-DEMO'

  async function handleCopyEmbed() {
    try {
      await copyText(embedSnippet)
      setCopiedEmbed(true)
      if (copyEmbedTimerRef.current) clearTimeout(copyEmbedTimerRef.current)
      copyEmbedTimerRef.current = setTimeout(() => setCopiedEmbed(false), 2600)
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
      if (copySponsorTimerRef.current) clearTimeout(copySponsorTimerRef.current)
      copySponsorTimerRef.current = setTimeout(() => setCopiedSponsor(false), 2600)
    } catch {
      setError('Không thể sao chép tự động mã tài trợ.')
    }
  }

  const kpiPending = loading || stats == null
  const kpiVal = (val) => (kpiPending ? '—' : (val ?? 0))

  return (
    <div className="pp-page">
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
      <header className="pp-header">
        <div className="pp-header-inner">
          <div className="pp-brand-block">
            <img src="/mark.svg" width="34" height="34" alt="" />
            <div>
              <h1 className="pp-brand-title">AcneTrack · Cổng Đối tác B2B</h1>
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
                Cổng cá nhân
              </a>
              <a href={`/partner-demo?partner=${encodeURIComponent(activePartner.id)}`}>
                <ExternalLink size={15} aria-hidden="true" />
                Website đối tác mẫu
              </a>
            </nav>
          </div>
        </div>
      </header>

      <main id="main-content" tabIndex={-1} className="pp-main">
        {error && (
          <p className="error quota-error" role="alert">
            {error}
          </p>
        )}

        {needsManualKey ? (
          <section className="pp-auth-card" aria-label="Xác thực khóa đối tác">
            <h2>Xác thực quyền truy cập đối tác</h2>
            <p>
              Chế độ vận hành thực yêu cầu nhập khóa xác thực đối tác (
              <code translate="no">X-Partner-Key</code>) cho{' '}
              <b>{demoPartnerTitle(activePartner)}</b> để tải lịch hẹn và gửi kiểm duyệt sản phẩm.
            </p>
            <form className="pp-auth-form" onSubmit={handleManualKeySubmit}>
              <input
                type="password"
                name="partner_key"
                autoComplete="off"
                spellCheck={false}
                aria-label="Khóa xác thực đối tác"
                className="pp-key-input"
                placeholder="Nhập khóa đối tác được cấp…"
                value={keyDraft}
                onChange={(e) => setKeyDraft(e.target.value)}
              />
              <button type="submit" className="primary" disabled={!keyDraft.trim()}>
                <KeyRound size={17} aria-hidden="true" />
                Kết nối Cổng Đối tác
              </button>
            </form>
            {authError && (
              <p className="error quota-error" role="alert">
                {authError}
              </p>
            )}
          </section>
        ) : !activePartner.demo_partner_key && storedKey ? (
          <div className="pp-key-bar">
            <span>Đang kết nối bằng khóa đối tác đã nhập cho phiên này.</span>
            <button type="button" className="secondary" onClick={clearManualKey}>
              Đổi khóa đối tác
            </button>
          </div>
        ) : null}

        <section className="pp-kpis" aria-label="Chỉ số tổng quan đối tác">
          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>Lượt đặt lịch</span>
              <CalendarCheck2 size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-val tabular-nums">{kpiVal(stats?.total_bookings)}</strong>
            <small>
              {kpiVal(stats?.bookings_with_ai_summary)} kèm Phiếu AI · {kpiVal(stats?.embed_scans)}{' '}
              quét widget
            </small>
          </div>

          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>Lịch chờ xác nhận</span>
              <AlertTriangle size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-val tabular-nums">{kpiVal(stats?.pending_bookings)}</strong>
            <small>
              {kpiVal(stats?.confirmed_bookings)} đã xác nhận · {kpiVal(stats?.completed_bookings)}{' '}
              hoàn tất
            </small>
          </div>

          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>SP đạt kiểm duyệt</span>
              <ShieldCheck size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-val tabular-nums">
              {kpiPending ? '—' : `${stats?.approved_products ?? 0}/${stats?.total_products ?? 0}`}
            </strong>
            <small>
              {kpiVal(stats?.warning_products)} cảnh báo · {kpiVal(stats?.rejected_products)} từ
              chối
            </small>
          </div>

          <div className="pp-kpi">
            <div className="pp-kpi-label">
              <span>Mã tài trợ lượt</span>
              <Ticket size={17} aria-hidden="true" />
            </div>
            <strong className="pp-kpi-code" translate="no">
              {sponsorCode}
            </strong>
            <small>
              Đã quy đổi {kpiVal(stats?.sponsor_redemptions)} lần (+
              {activePartner.sponsor_extra_scans || 5} lượt/mã)
            </small>
          </div>
        </section>

        <div className="pp-tabs" role="tablist" aria-label="Phân khu Cổng Đối tác">
          {TABS.map(([key, label, Icon]) => (
            <button
              key={key}
              ref={(el) => {
                tabRefs.current[key] = el
              }}
              id={`pp-tab-${key}`}
              type="button"
              role="tab"
              aria-selected={tab === key}
              aria-controls={`pp-panel-${key}`}
              tabIndex={tab === key ? 0 : -1}
              className="pp-tab"
              onClick={() => handleTabChange(key)}
              onKeyDown={handleTabKeyDown}
            >
              <Icon size={17} aria-hidden="true" />
              {label}
            </button>
          ))}
        </div>

        {tab === 'bookings' && (
          <section
            id="pp-panel-bookings"
            role="tabpanel"
            aria-labelledby="pp-tab-bookings"
            tabIndex={0}
            className="pp-panel"
          >
            <div className="pp-panel-head">
              <div>
                <h2>Lịch hẹn khách hàng ({bookings.length})</h2>
                <p>
                  Lịch hẹn đặt từ Widget nhúng và cổng cá nhân đổ trực tiếp về{' '}
                  <b>{demoPartnerTitle(activePartner)}</b> theo thời gian thực.
                </p>
              </div>
              <button
                type="button"
                className="secondary"
                disabled={loading || needsManualKey}
                onClick={() => loadPartnerData()}
              >
                <RefreshCw size={16} aria-hidden="true" />
                Làm mới
              </button>
            </div>

            {actionNotice && (
              <p className="quota-ok" role="status">
                {actionNotice}
              </p>
            )}

            {loading ? (
              <p className="busy" role="status">
                <LoaderCircle size={18} aria-hidden="true" />
                Đang tải danh sách lịch hẹn…
              </p>
            ) : needsManualKey ? (
              <div className="empty pp-empty-box">
                <p>
                  Vui lòng nhập khóa xác thực đối tác ở khung phía trên để xem danh sách lịch hẹn.
                </p>
              </div>
            ) : bookings.length === 0 ? (
              <div className="empty pp-empty-box">
                <p>
                  Chưa có lịch hẹn nào cho đối tác này. Hãy thử đặt lịch từ{' '}
                  <a
                    href={`/partner-demo?partner=${encodeURIComponent(activePartner.id)}`}
                    className="pp-inline-link"
                  >
                    Website đối tác mẫu
                  </a>
                  .
                </p>
              </div>
            ) : (
              <div className="pp-booking-list">
                {bookings.map((b, idx) => {
                  const st = STATUS_META[b.status] || STATUS_META.moi
                  const busyRow = updatingBookingId === b.id
                  const confirmingCancel = confirmCancelId === b.id
                  return (
                    <article className="pp-booking-card" key={b.id}>
                      <div className="pp-booking-top">
                        <div className="pp-booking-who">
                          <h3>
                            {b.patient_name}{' '}
                            <span className="pp-booking-id" translate="no">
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
                        <div className="pp-booking-badges">
                          <span className="pp-source-tag">
                            {b.source === 'embed' ? 'Từ Widget nhúng' : 'Từ tài khoản cá nhân'}
                          </span>
                          <span className={`pp-status-pill ${st.cls}`}>{st.label}</span>
                        </div>
                      </div>

                      {b.note && (
                        <p className="pp-booking-note">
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
                        {confirmingCancel ? (
                          <div
                            className="pp-cancel-confirm"
                            role="group"
                            aria-label="Xác nhận hủy lịch hẹn"
                          >
                            <span>Xác nhận hủy lịch này?</span>
                            <button
                              type="button"
                              className="pp-act-btn is-cancel"
                              disabled={busyRow}
                              onClick={() => updateBookingStatus(b.id, 'da_huy')}
                            >
                              Xác nhận hủy
                            </button>
                            <button
                              type="button"
                              className="pp-act-btn"
                              disabled={busyRow}
                              onClick={() => setConfirmCancelId('')}
                            >
                              Giữ lại
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            className="pp-act-btn is-cancel"
                            disabled={busyRow || b.status === 'da_huy'}
                            onClick={() => setConfirmCancelId(b.id)}
                          >
                            <XCircle size={15} aria-hidden="true" />
                            Hủy
                          </button>
                        )}
                      </div>
                    </article>
                  )
                })}
              </div>
            )}
          </section>
        )}

        {tab === 'vetting' && (
          <section
            id="pp-panel-vetting"
            role="tabpanel"
            aria-labelledby="pp-tab-vetting"
            tabIndex={0}
            className="pp-panel"
          >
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
              <div className="pp-vet-col">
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
                        name="product_name"
                        autoComplete="off"
                        required
                        minLength={2}
                        placeholder="Ví dụ: Gel rửa mặt dịu nhẹ pH 5.5…"
                        value={vetForm.name}
                        onChange={(e) => setVetForm((f) => ({ ...f, name: e.target.value }))}
                      />
                    </label>
                    <label className="ew-field">
                      Danh mục
                      <select
                        name="category"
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
                        name="brand"
                        autoComplete="off"
                        placeholder="Tên thương hiệu…"
                        value={vetForm.brand}
                        onChange={(e) => setVetForm((f) => ({ ...f, brand: e.target.value }))}
                      />
                    </label>
                    <label className="ew-field">
                      Giá tham khảo
                      <input
                        type="text"
                        name="price_hint"
                        autoComplete="off"
                        placeholder="245.000đ / 150ml…"
                        value={vetForm.price_hint}
                        onChange={(e) => setVetForm((f) => ({ ...f, price_hint: e.target.value }))}
                      />
                    </label>
                  </div>

                  <label className="ew-field">
                    Bảng thành phần INCI
                    <textarea
                      name="ingredients"
                      autoComplete="off"
                      spellCheck={false}
                      rows={3}
                      placeholder="Aqua, Glycerin, Niacinamide, Panthenol…"
                      value={vetForm.ingredients}
                      onChange={(e) => setVetForm((f) => ({ ...f, ingredients: e.target.value }))}
                    />
                  </label>

                  <label className="ew-field">
                    Mô tả công dụng &amp; nội dung quảng cáo
                    <textarea
                      name="claims"
                      autoComplete="off"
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
                        name="manufacturer"
                        autoComplete="off"
                        placeholder="Nhà máy đạt chuẩn CGMP / ISO 22716…"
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
                        name="registration_number"
                        autoComplete="off"
                        spellCheck={false}
                        placeholder="001824/26/CBMP-HCM…"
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
                    <p className="error quota-error" role="alert">
                      {vetError}
                    </p>
                  )}

                  <button type="submit" className="primary" disabled={vetBusy || needsManualKey}>
                    <ShieldCheck size={18} aria-hidden="true" />
                    {vetBusy ? 'Đang chấm điểm 4 trụ cột…' : 'Chấm điểm kiểm duyệt 4 trụ cột'}
                  </button>
                </form>
              </div>

              <div className="pp-vet-result">
                <h3 className="pp-vet-heading">Kết quả kiểm duyệt trực tiếp</h3>
                <p className="sr-only" role="status" aria-live="polite">
                  {vetNotice}
                </p>
                {latestVetted?.vetting ? (
                  <>
                    <div className="pp-vet-prod-name">{latestVetted.name}</div>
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

            <div className="pp-catalog-section">
              <h3 className="pp-catalog-heading">
                Danh mục sản phẩm của {demoPartnerTitle(activePartner)} ({products.length})
              </h3>
              <div className="pp-prod-grid">
                {products.map((item) => (
                  <article className="pp-prod-item" key={item.id || item.name}>
                    <div className="ew-prod-top">
                      <h4>{item.name}</h4>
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
          <section
            id="pp-panel-embed"
            role="tabpanel"
            aria-labelledby="pp-tab-embed"
            tabIndex={0}
            className="pp-panel"
          >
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
              <code translate="no">{embedSnippet}</code>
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
                Mở Website đối tác mẫu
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
                  Trang cá nhân giữ nguyên X-Frame-Options: DENY; chỉ tuyến nhúng mở frame-ancestors
                  cho tên miền đã cấp phép của đối tác.
                </span>
              </div>
              <div className="pp-sec-card">
                <strong>
                  <ShieldCheck size={15} aria-hidden="true" />
                  Không dùng cookie bên thứ ba
                </strong>
                <span>
                  Widget xác thực bằng token ký HMAC qua header{' '}
                  <code translate="no">X-Embed-Session</code> lưu trong phiên trình duyệt, chạy mượt
                  trên Safari và Chrome.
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
          <section
            id="pp-panel-sponsor"
            role="tabpanel"
            aria-labelledby="pp-tab-sponsor"
            tabIndex={0}
            className="pp-panel"
          >
            <div className="pp-panel-head">
              <div>
                <h2>Gói tài trợ lượt quét &amp; Mô hình phân tách B2B</h2>
                <p>
                  Đối tác tài trợ mở rộng lượt phân tích AI miễn phí cho cộng đồng người dùng cá
                  nhân mà không ảnh hưởng đến tính trung lập y khoa.
                </p>
              </div>
            </div>

            <div className="pp-sponsor-hero">
              <div className="pp-sponsor-copy">
                <span className="pp-sponsor-eyebrow">
                  Mã tài trợ của {demoPartnerTitle(activePartner)}
                </span>
                <div className="pp-sponsor-code-lg" translate="no">
                  {sponsorCode}
                </div>
                <span className="pp-sponsor-sub">
                  Mỗi lần nhập trên tài khoản cá nhân cộng thêm{' '}
                  <b>+{activePartner.sponsor_extra_scans || 5} lượt phân tích ảnh AI</b> · Đã quy
                  đổi: <b className="tabular-nums">{kpiVal(stats?.sponsor_redemptions)} lượt</b>.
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
                Đã sao chép mã <span translate="no">{sponsorCode}</span>. Bạn có thể thử nhập tại
                nút hạn mức trên trang cá nhân.
              </p>
            )}

            <div className="pp-model-grid">
              <article className="pp-model-card">
                <h3>1. Tài khoản cá nhân dễ tiếp cận</h3>
                <p>
                  Người dùng cá nhân có sẵn 3 lượt phân tích ảnh da AI mỗi tuần. Riêng mục Soi sản
                  phẩm &amp; Lá chắn chống Kem Trộn, theo dõi lịch sử và xuất PDF luôn miễn phí
                  100%.
                </p>
              </article>
              <article className="pp-model-card">
                <h3>2. Tài trợ lượt qua đối tác B2B</h3>
                <p>
                  Phòng khám da liễu và hãng dược mỹ phẩm đạt chuẩn trả phí nhúng Widget &amp; tài
                  trợ mã mở khóa thêm lượt quét cho bệnh nhân/khách hàng của mình.
                </p>
              </article>
              <article className="pp-model-card">
                <h3>3. Ranh giới an toàn tuyệt đối</h3>
                <p>
                  Không bán vị trí ưu tiên khi phát hiện cờ đỏ lâm sàng. Sản phẩm chăm sóc không kê
                  đơn của đối tác bắt buộc vượt qua 4 trụ cột kiểm duyệt (≥ 80 điểm, không vi phạm
                  từ chối tự động) mới được gợi ý.
                </p>
              </article>
            </div>
          </section>
        )}
      </main>
    </div>
  )
}
