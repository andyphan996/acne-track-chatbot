import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  CalendarCheck,
  CalendarClock,
  CheckCircle2,
  Image as ImageIcon,
  LoaderCircle,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react'
import VettingBadge from './VettingBadge'
import { SEVERITY_LABELS } from './ResultDashboard'
import { prepareImage } from './image'
import { total } from './views'
import './partner.css'

const GUIDE_URL = typeof __GUIDE_URL__ !== 'undefined' ? __GUIDE_URL__ : '/guide.png'

const DEFAULT_PARTNER = {
  id: 'pk-minh-khang',
  name: 'Phòng khám Da liễu Minh Khang (Demo)',
  type: 'clinic',
  tagline: 'Thăm khám mụn chuẩn y khoa · Minh bạch phác đồ & sản phẩm an toàn',
  services: [
    'Khám bác sĩ da liễu & soi da chuyên sâu',
    'Tư vấn phác đồ trị mụn & phục hồi hàng rào da',
    'Tái khám đánh giá tiến triển sau điều trị',
  ],
  slots: ['09:00 - 10:00', '10:30 - 11:30', '14:00 - 15:00', '16:00 - 17:00', '18:00 - 19:00'],
}

const CATEGORY_LABELS = {
  sua_rua_mat: 'Sữa rửa mặt',
  sua_tam: 'Sữa tắm dịu nhẹ',
  duong_am: 'Dưỡng ẩm không bít tắc',
  chong_nang: 'Chống nắng không nhân mụn',
  cham_mun_diu_nhe: 'Gel chăm sóc dịu nhẹ',
}

function readPartnerFromUrl(explicitId) {
  if (explicitId) return explicitId
  if (typeof window === 'undefined') return 'pk-minh-khang'
  const params = new URLSearchParams(window.location.search)
  return params.get('partner') || 'pk-minh-khang'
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
    // Ignore storage restriction inside strict cross-origin sandboxes.
  }
}

function optionText(item) {
  if (typeof item === 'string') return item
  return item?.label || item?.name || item?.title || String(item || '')
}

function localDateOffset(days = 0) {
  const now = new Date(Date.now() + days * 86400000)
  return new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10)
}

function parseErrorMessage(data) {
  const detail = data?.detail
  if (typeof detail === 'string') return detail
  if (detail?.message) return detail.message
  if (Array.isArray(detail?.issues)) return detail.issues.map((i) => i.message).join(' ')
  return 'Không xử lý được yêu cầu. Hãy thử lại.'
}

export default function EmbedWidget({ partnerId: propPartnerId }) {
  const partnerId = readPartnerFromUrl(propPartnerId)
  const storageKey = `acne_embed_session:${partnerId}`

  const [token, setToken] = useState(() => safeSessionGet(storageKey))
  const tokenRef = useRef(token)
  const [partner, setPartner] = useState({ ...DEFAULT_PARTNER, id: partnerId })
  const [catalogProducts, setCatalogProducts] = useState([])
  const [initLoading, setInitLoading] = useState(true)
  const [initError, setInitError] = useState('')

  const [step, setStep] = useState(1) // 1: ảnh da, 2: định hướng & SP, 3: đặt lịch
  const [photoFile, setPhotoFile] = useState(null)
  const [photoPreview, setPhotoPreview] = useState('')
  const [consent, setConsent] = useState(false)
  const [scanBusy, setScanBusy] = useState('')
  const [scanError, setScanError] = useState('')
  const [scan, setScan] = useState(null)
  const [recs, setRecs] = useState(null)

  const today = localDateOffset(0)
  const [service, setService] = useState(DEFAULT_PARTNER.services[0])
  const [bookingDate, setBookingDate] = useState(() => localDateOffset(1))
  const [timeSlot, setTimeSlot] = useState(DEFAULT_PARTNER.slots[0])
  const [patientName, setPatientName] = useState('')
  const [contact, setContact] = useState('')
  const [note, setNote] = useState('')
  const [attachAiSummary, setAttachAiSummary] = useState(true)
  const [bookingBusy, setBookingBusy] = useState(false)
  const [bookingError, setBookingError] = useState('')
  const [bookingReceipt, setBookingReceipt] = useState(null)

  const fileInputRef = useRef(null)

  const issueEmbedSession = useCallback(
    async (signal) => {
      const res = await fetch('/api/embed/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ partner_id: partnerId }),
        signal,
      })
      const data = await res.json().catch(() => null)
      if (!res.ok || !data?.token) {
        throw new Error(parseErrorMessage(data))
      }
      tokenRef.current = data.token
      setToken(data.token)
      safeSessionSet(storageKey, data.token)
      return data.token
    },
    [partnerId, storageKey],
  )

  const embedApi = useCallback(
    async (path, options = {}, retried = false) => {
      const currentToken = tokenRef.current || (await issueEmbedSession(options.signal))
      const headers = new Headers(options.headers || {})
      if (currentToken) headers.set('X-Embed-Session', currentToken)

      let res
      try {
        res = await fetch(path, { ...options, headers })
      } catch {
        throw new Error('Không thể kết nối máy chủ AcneTrack. Hãy kiểm tra mạng và thử lại.')
      }

      if (res.status === 401 && !retried) {
        await issueEmbedSession(options.signal)
        return embedApi(path, options, true)
      }
      if (res.status === 204) return null
      const data = await res.json().catch(() => null)
      if (!res.ok || !data) {
        const err = new Error(parseErrorMessage(data))
        err.status = res.status
        if (data?.detail && typeof data.detail === 'object') err.data = data.detail
        throw err
      }
      return data
    },
    [issueEmbedSession],
  )

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    async function boot() {
      setInitLoading(true)
      setInitError('')
      try {
        await issueEmbedSession(signal)
        const cfg = await embedApi(`/api/embed/config?partner=${encodeURIComponent(partnerId)}`, {
          signal,
        })
        if (signal.aborted) return
        const p = cfg?.partner && typeof cfg.partner === 'object' ? cfg.partner : cfg
        const merged = {
          ...DEFAULT_PARTNER,
          ...p,
          id: p?.id || partnerId,
          services:
            Array.isArray(p?.services) && p.services.length > 0
              ? p.services.map(optionText)
              : DEFAULT_PARTNER.services,
          slots:
            Array.isArray(p?.slots) && p.slots.length > 0
              ? p.slots.map(optionText)
              : DEFAULT_PARTNER.slots,
        }
        setPartner(merged)
        setService(merged.services[0] || '')
        setTimeSlot(merged.slots[0] || '')
        if (Array.isArray(cfg?.products)) {
          setCatalogProducts(cfg.products)
        }
      } catch (err) {
        if (!signal.aborted) {
          setInitError(err.message || 'Không tải được cấu hình đối tác.')
        }
      } finally {
        if (!signal.aborted) setInitLoading(false)
      }
    }
    boot()
    return () => controller.abort()
  }, [partnerId, issueEmbedSession, embedApi])

  useEffect(() => {
    if (!photoFile) {
      setPhotoPreview('')
      return
    }
    const url = URL.createObjectURL(photoFile)
    setPhotoPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [photoFile])

  async function handleFileSelect(rawFile) {
    if (!rawFile || scanBusy) return
    setScanError('')
    setScanBusy('Đang chuẩn bị ảnh…')
    try {
      const prepared = await prepareImage(rawFile)
      setPhotoFile(prepared)
    } catch (err) {
      setScanError(err.message)
    } finally {
      setScanBusy('')
    }
  }

  async function loadDemoSample() {
    if (scanBusy) return
    setScanError('')
    setScanBusy('Đang nạp ảnh mẫu minh họa…')
    try {
      const res = await fetch(GUIDE_URL)
      if (!res.ok) throw new Error('Không tải được ảnh mẫu minh họa.')
      const blob = await res.blob()
      const format = GUIDE_URL.endsWith('.webp') ? 'webp' : 'png'
      const sampleFile = new File([blob], `sample.${format}`, { type: `image/${format}` })
      const prepared = await prepareImage(sampleFile)
      setPhotoFile(prepared)
    } catch (err) {
      setScanError(err.message || 'Không tải được ảnh mẫu minh họa.')
    } finally {
      setScanBusy('')
    }
  }

  async function runEmbedScan() {
    if (!photoFile || !consent || scanBusy) return
    setScanError('')
    setScanBusy('Đang phân tích ảnh da bằng AI…')
    try {
      const form = new FormData()
      form.append('image', photoFile)
      form.append('consent', 'true')
      form.append('on_treatment', 'false')
      const createdScan = await embedApi('/api/scans', { method: 'POST', body: form })
      setScan(createdScan)
      setAttachAiSummary(true)

      setScanBusy('Đang kiểm tra gợi ý an toàn của đối tác…')
      try {
        const recData = await embedApi(
          `/api/scans/${encodeURIComponent(createdScan.id)}/recommendations?partner=${encodeURIComponent(partnerId)}`,
        )
        setRecs(recData)
      } catch {
        setRecs(null)
      }
      setStep(2)
    } catch (err) {
      setScanError(err.message)
    } finally {
      setScanBusy('')
    }
  }

  async function submitBooking(event) {
    event.preventDefault()
    if (bookingBusy) return
    if (!patientName.trim() || !contact.trim()) {
      setBookingError('Vui lòng nhập họ tên và số điện thoại hoặc Zalo liên hệ.')
      return
    }
    setBookingBusy(true)
    setBookingError('')
    try {
      const slotLabel = bookingDate ? `${bookingDate} · ${timeSlot}` : timeSlot
      const payload = {
        partner_id: partnerId,
        source: 'embed',
        scan_id: scan?.id || null,
        patient_name: patientName.trim(),
        contact: contact.trim(),
        service,
        slot: slotLabel,
        note: note.trim(),
        attach_ai_summary: Boolean(scan && attachAiSummary),
      }
      const res = await embedApi('/api/bookings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const created = res?.booking && typeof res.booking === 'object' ? res.booking : res
      setBookingReceipt({
        id: created?.id || created?.booking_id || 'BK-DEMO',
        service: created?.service || service,
        slot: created?.slot || slotLabel,
        patient_name: created?.patient_name || patientName.trim(),
        contact: created?.contact || contact.trim(),
        attached: Boolean(created?.ai_summary || (scan && attachAiSummary)),
      })
    } catch (err) {
      setBookingError(err.message)
    } finally {
      setBookingBusy(false)
    }
  }

  function resetAll() {
    setPhotoFile(null)
    setConsent(false)
    setScan(null)
    setRecs(null)
    setScanError('')
    setBookingError('')
    setBookingReceipt(null)
    setNote('')
    setStep(1)
  }

  const isPharmacy = partner.type === 'pharmacy'
  const activeCount = scan?.vision ? total(scan.vision) : 0
  const darkSpotCount = scan?.vision?.dark_spots?.length || 0
  const severity = scan?.vision?.severity
  const isLocked = Boolean(recs?.locked)
  const visibleProducts = isLocked ? [] : recs?.products?.length ? recs.products : catalogProducts
  const partnerInitial = (partner.name || 'A').trim().charAt(0).toUpperCase()

  return (
    <div className={`ew-shell${isPharmacy ? ' is-pharmacy' : ''}`}>
      <article className="ew-card" aria-label={`Widget tư vấn ${partner.name}`}>
        <header className="ew-head">
          <div className="ew-brand">
            <div className="ew-avatar" aria-hidden="true">
              {partnerInitial}
            </div>
            <div className="ew-title-wrap">
              <h1>{partner.name}</h1>
              {partner.tagline && <p className="ew-tagline">{partner.tagline}</p>}
              <span className="ew-powered">
                <ShieldCheck size={13} aria-hidden="true" />
                Đối tác minh họa · Powered by AcneTrack
              </span>
            </div>
          </div>
        </header>

        <div className="ew-steps" role="tablist" aria-label="Các bước tư vấn nhanh">
          <button
            type="button"
            role="tab"
            aria-selected={step === 1}
            className={`ew-step-btn${step === 1 ? ' is-active' : ''}${scan ? ' is-done' : ''}`}
            onClick={() => setStep(1)}
          >
            <span className="ew-step-num">1</span>
            <span>Ảnh da</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={step === 2}
            disabled={!scan}
            className={`ew-step-btn${step === 2 ? ' is-active' : ''}${scan && step > 2 ? ' is-done' : ''}`}
            onClick={() => scan && setStep(2)}
          >
            <span className="ew-step-num">2</span>
            <span>Định hướng</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={step === 3}
            className={`ew-step-btn${step === 3 ? ' is-active' : ''}${bookingReceipt ? ' is-done' : ''}`}
            onClick={() => setStep(3)}
          >
            <span className="ew-step-num">3</span>
            <span>Đặt lịch</span>
          </button>
        </div>

        <div className="ew-body">
          {initLoading && (
            <p className="busy" role="status">
              <LoaderCircle size={18} aria-hidden="true" />
              Đang kết nối phiên nhúng an toàn…
            </p>
          )}
          {initError && (
            <p className="error" role="alert">
              {initError}
            </p>
          )}

          {!initLoading && step === 1 && (
            <>
              <div className="ew-dropzone">
                <input
                  ref={fileInputRef}
                  type="file"
                  hidden
                  accept="image/jpeg,image/png,image/webp"
                  onChange={(e) => {
                    handleFileSelect(e.target.files?.[0])
                    e.target.value = ''
                  }}
                />
                {photoPreview ? (
                  <img
                    src={photoPreview}
                    alt="Ảnh khuôn mặt đã chọn để phân tích"
                    className="ew-thumb"
                  />
                ) : (
                  <p className="ew-hint">
                    Tải ảnh chính diện ánh sáng tự nhiên hoặc dùng ảnh mẫu minh họa để nhận tóm tắt
                    AI trước khi đặt lịch cùng {partner.name}.
                  </p>
                )}
                <div className="ew-drop-actions">
                  <button
                    type="button"
                    className="secondary"
                    disabled={Boolean(scanBusy)}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload size={17} aria-hidden="true" />
                    {photoFile ? 'Đổi ảnh khác' : 'Chọn ảnh da'}
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    disabled={Boolean(scanBusy)}
                    onClick={loadDemoSample}
                  >
                    <ImageIcon size={17} aria-hidden="true" />
                    Dùng ảnh mẫu minh họa
                  </button>
                </div>
              </div>

              <label className="ew-consent">
                <input
                  type="checkbox"
                  checked={consent}
                  disabled={Boolean(scanBusy)}
                  onChange={(e) => setConsent(e.target.checked)}
                />
                <span>
                  Tôi đồng ý gửi ảnh để AcneTrack phân tích tham khảo trong phiên nhúng này (không
                  dùng cookie bên thứ ba).
                </span>
              </label>

              {scanError && (
                <p className="error" role="alert">
                  {scanError}
                </p>
              )}

              {scanBusy ? (
                <p className="busy" role="status">
                  <LoaderCircle size={18} aria-hidden="true" />
                  {scanBusy}
                </p>
              ) : (
                <button
                  type="button"
                  className="primary"
                  disabled={!photoFile || !consent || !token}
                  onClick={runEmbedScan}
                >
                  <Sparkles size={18} aria-hidden="true" />
                  Phân tích ảnh da ngay
                </button>
              )}

              <button type="button" className="ew-skip-link" onClick={() => setStep(3)}>
                Đặt lịch khám / tư vấn trực tiếp không cần quét ảnh
              </button>
            </>
          )}

          {!initLoading && step === 2 && scan && (
            <>
              <div className="ew-metrics" aria-label="Tóm tắt chỉ số AI">
                <div className="ew-metric">
                  <span>Mụn hoạt động</span>
                  <strong className="tabular-nums">{activeCount} nốt</strong>
                </div>
                <div className="ew-metric">
                  <span>Vết thâm</span>
                  <strong className="tabular-nums">{darkSpotCount} vết</strong>
                </div>
                <div className="ew-metric">
                  <span>Mức độ ước tính</span>
                  <strong>{severity ? SEVERITY_LABELS[severity] || severity : 'Nhẹ / Ít'}</strong>
                </div>
              </div>

              {scan.demo && (
                <p className="notice" style={{ margin: 0 }}>
                  Dữ liệu minh họa (Demo): kết quả chỉ dùng để trình diễn luồng tư vấn an toàn.
                </p>
              )}

              {isLocked ? (
                <section className="ew-lock-box" role="alert">
                  <div className="ew-lock-head">
                    <ShieldAlert size={18} aria-hidden="true" />
                    <span>Cổng Khóa An toàn đang kích hoạt</span>
                  </div>
                  <p>
                    {recs?.lock_reason ||
                      'Tình trạng da có dấu hiệu cần bác sĩ da liễu thăm khám trực tiếp. Hệ thống tạm ẩn gợi ý mỹ phẩm để đảm bảo an toàn.'}
                  </p>
                </section>
              ) : (
                visibleProducts.length > 0 && (
                  <section className="ew-prod-list" aria-label="Sản phẩm hỗ trợ đã kiểm duyệt">
                    <div className="ew-prod-top">
                      <strong style={{ fontSize: '14.5px' }}>
                        Sản phẩm OTC đạt kiểm duyệt 4 trụ cột
                      </strong>
                      <span className="ew-demo-pill">Sản phẩm minh họa (Demo)</span>
                    </div>
                    {visibleProducts.slice(0, 3).map((item) => (
                      <div className="ew-prod-card" key={item.id || item.name}>
                        <div className="ew-prod-top">
                          <span className="ew-prod-name">{item.name}</span>
                          {item.vetting && (
                            <VettingBadge vetting={item.vetting} compact expandable />
                          )}
                        </div>
                        <div className="ew-prod-meta">
                          {item.category && (
                            <span>{CATEGORY_LABELS[item.category] || item.category}</span>
                          )}
                          {item.price_hint && <span>{item.price_hint}</span>}
                        </div>
                        {item.why_match && <p className="ew-hint">{item.why_match}</p>}
                      </div>
                    ))}
                  </section>
                )
              )}

              <button type="button" className="primary" onClick={() => setStep(3)}>
                <CalendarClock size={18} aria-hidden="true" />
                Đặt lịch khám / tư vấn ngay
              </button>
            </>
          )}

          {!initLoading && step === 3 && (
            <>
              {bookingReceipt ? (
                <section className="ew-receipt" role="status">
                  <div className="ew-receipt-head">
                    <CheckCircle2 size={24} aria-hidden="true" />
                    <h2>Đặt lịch thành công</h2>
                  </div>
                  <p style={{ fontSize: '13.5px' }}>
                    Yêu cầu của bạn đã được chuyển tới <b>{partner.name}</b>.
                  </p>
                  <div>
                    <span style={{ fontSize: '12px', display: 'block', marginBottom: '4px' }}>
                      Mã lịch hẹn của bạn
                    </span>
                    <span className="ew-receipt-code">{bookingReceipt.id}</span>
                  </div>
                  <dl className="ew-receipt-dl">
                    <div>
                      <dt>Dịch vụ</dt>
                      <dd>{bookingReceipt.service}</dd>
                    </div>
                    <div>
                      <dt>Khung giờ</dt>
                      <dd>{bookingReceipt.slot}</dd>
                    </div>
                    <div>
                      <dt>Khách hàng</dt>
                      <dd>{bookingReceipt.patient_name}</dd>
                    </div>
                    <div>
                      <dt>Liên hệ</dt>
                      <dd>{bookingReceipt.contact}</dd>
                    </div>
                    <div>
                      <dt>Phiếu tóm tắt AI</dt>
                      <dd>
                        {bookingReceipt.attached ? 'Đã đính kèm cho bác sĩ' : 'Không đính kèm'}
                      </dd>
                    </div>
                  </dl>
                  <button type="button" className="secondary" onClick={resetAll}>
                    Thực hiện lượt tư vấn mới
                  </button>
                </section>
              ) : (
                <form className="ew-form" onSubmit={submitBooking}>
                  <label className="ew-field">
                    Dịch vụ tư vấn / thăm khám
                    <select value={service} onChange={(e) => setService(e.target.value)}>
                      {partner.services.map((srv) => (
                        <option key={srv} value={srv}>
                          {srv}
                        </option>
                      ))}
                    </select>
                  </label>

                  <div className="ew-row-2">
                    <label className="ew-field">
                      Ngày hẹn
                      <input
                        type="date"
                        min={today}
                        value={bookingDate}
                        required
                        onChange={(e) => setBookingDate(e.target.value)}
                      />
                    </label>
                    <label className="ew-field">
                      Khung giờ
                      <select value={timeSlot} onChange={(e) => setTimeSlot(e.target.value)}>
                        {partner.slots.map((sl) => (
                          <option key={sl} value={sl}>
                            {sl}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <div className="ew-row-2">
                    <label className="ew-field">
                      Họ và tên
                      <input
                        type="text"
                        required
                        maxLength={80}
                        placeholder="Nguyễn Minh Anh"
                        value={patientName}
                        onChange={(e) => setPatientName(e.target.value)}
                      />
                    </label>
                    <label className="ew-field">
                      Số điện thoại / Zalo
                      <input
                        type="text"
                        required
                        maxLength={40}
                        placeholder="0901 234 567"
                        value={contact}
                        onChange={(e) => setContact(e.target.value)}
                      />
                    </label>
                  </div>

                  <label className="ew-field">
                    Ghi chú thêm (tùy chọn)
                    <textarea
                      maxLength={300}
                      placeholder="Tình trạng da gần đây hoặc sản phẩm đang dùng…"
                      value={note}
                      onChange={(e) => setNote(e.target.value)}
                    />
                  </label>

                  {scan ? (
                    <label className="ew-ai-attach">
                      <input
                        type="checkbox"
                        checked={attachAiSummary}
                        onChange={(e) => setAttachAiSummary(e.target.checked)}
                      />
                      <span>
                        <b>Đính kèm Phiếu tóm tắt AI cho bác sĩ/dược sĩ</b>
                        <small>
                          Chỉ chia sẻ số lượng tổn thương, mức độ ước tính và cảnh báo an toàn;
                          không tự động gửi ảnh gốc ngoài ý muốn.
                        </small>
                      </span>
                    </label>
                  ) : (
                    <p className="ew-hint">
                      Mẹo: Quét ảnh ở Bước 1 nếu bạn muốn đính kèm Phiếu tóm tắt AI cho buổi khám.
                    </p>
                  )}

                  {bookingError && (
                    <p className="error" role="alert" style={{ margin: 0 }}>
                      {bookingError}
                    </p>
                  )}

                  <button type="submit" className="primary" disabled={bookingBusy || !token}>
                    <CalendarCheck size={18} aria-hidden="true" />
                    {bookingBusy ? 'Đang gửi lịch hẹn…' : 'Đặt lịch khám / tư vấn ngay'}
                  </button>
                </form>
              )}
            </>
          )}
        </div>

        <footer className="ew-foot">
          Chỉ mang tính tham khảo, không thay thế chẩn đoán bác sĩ · Đối tác minh họa (Demo)
        </footer>
      </article>
    </div>
  )
}
