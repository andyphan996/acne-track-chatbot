import React, { useEffect, useRef, useState } from 'react'
import {
  Building2,
  CalendarClock,
  Check,
  Clock,
  FlaskConical,
  LoaderCircle,
  Lock,
  MapPin,
  Phone,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Stethoscope,
  X,
} from 'lucide-react'
import VettingBadge from './VettingBadge'
import './shield.css'

export const CATEGORY_LABELS = {
  sua_rua_mat: 'Sữa rửa mặt dịu nhẹ',
  sua_tam: 'Sữa tắm dịu nhẹ',
  duong_am: 'Dưỡng ẩm phục hồi',
  chong_nang: 'Chống nắng không bít tắc',
  cham_mun_diu_nhe: 'Gel chấm dịu nhẹ',
  serum_kem_duong: 'Serum / Kem dưỡng',
  khac: 'Chăm sóc da',
}

function normalizeService(item) {
  if (typeof item === 'string') return item
  if (item && typeof item === 'object') return item.name || item.label || item.title || ''
  return ''
}

function normalizeServices(clinic) {
  const raw = Array.isArray(clinic?.services) ? clinic.services : []
  const list = raw.map(normalizeService).filter(Boolean)
  if (list.length > 0) return list
  return clinic?.type === 'pharmacy'
    ? ['Tư vấn chọn sản phẩm dịu nhẹ', 'Soi bảng thành phần INCI cùng dược sĩ']
    : ['Khám & soi da liễu tổng quát', 'Tư vấn lộ trình chăm sóc da mụn']
}

function normalizeSlots(clinic) {
  const raw = Array.isArray(clinic?.slots) ? clinic.slots : []
  const list = raw
    .map((s) => (typeof s === 'string' ? s : s?.label || s?.time || ''))
    .filter(Boolean)
  return list.length > 0 ? list : ['09:00', '10:30', '14:30', '16:00']
}

function localDateOffset(days = 0) {
  const d = new Date(Date.now() + days * 24 * 3600 * 1000)
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10)
}

export function ClinicBookingModal({ api, clinic, scanId = null, source = 'b2c', onClose }) {
  const dialogRef = useRef(null)
  const previousFocusRef = useRef(null)
  const closedRef = useRef(false)
  const services = normalizeServices(clinic)
  const slots = normalizeSlots(clinic)
  const today = localDateOffset(0)

  const [patientName, setPatientName] = useState('')
  const [contact, setContact] = useState('')
  const [service, setService] = useState(services[0] || '')
  const [date, setDate] = useState(() => localDateOffset(1))
  const [timeSlot, setTimeSlot] = useState(slots[0] || '')
  const [note, setNote] = useState('')
  const [attachSummary, setAttachSummary] = useState(Boolean(scanId))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [created, setCreated] = useState(null)

  useEffect(() => {
    previousFocusRef.current =
      typeof document !== 'undefined' && document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null
    const el = dialogRef.current
    if (!el) return
    if (typeof el.showModal === 'function' && !el.open) {
      try {
        el.showModal()
      } catch {
        // Fallback when dialog is already open or unsupported
      }
    }
    return () => {
      const prev = previousFocusRef.current
      if (prev && typeof prev.focus === 'function' && prev.isConnected) {
        queueMicrotask(() => {
          if (prev.isConnected) prev.focus()
        })
      }
    }
  }, [])

  function finishClose() {
    if (closedRef.current) return
    closedRef.current = true
    onClose?.()
  }

  function closeModal() {
    if (busy) return
    if (dialogRef.current?.open && typeof dialogRef.current.close === 'function') {
      dialogRef.current.close()
    }
    finishClose()
  }

  async function handleSubmit(e) {
    e.preventDefault()
    if (busy) return
    const trimmedName = patientName.trim()
    const trimmedContact = contact.trim()
    if (trimmedName.length < 2 || trimmedContact.length < 4) {
      setError('Vui lòng nhập họ tên (tối thiểu 2 ký tự) và số điện thoại hoặc Zalo hợp lệ.')
      return
    }
    setBusy(true)
    setError('')
    try {
      const slotValue = date && timeSlot ? `${date} · ${timeSlot}` : timeSlot || date
      const res = await api('/api/bookings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          partner_id: clinic.id,
          source,
          scan_id: scanId || null,
          patient_name: trimmedName,
          contact: trimmedContact,
          service,
          slot: slotValue,
          note: note.trim(),
          attach_ai_summary: Boolean(scanId && attachSummary),
        }),
      })
      setCreated(res?.booking || res)
    } catch (err) {
      setError(err.message || 'Chưa tạo được lịch hẹn. Vui lòng thử lại.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="cr-modal"
      aria-labelledby="cr-booking-title"
      onCancel={(e) => {
        e.preventDefault()
        if (!busy) closeModal()
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current && !busy) closeModal()
      }}
      onClose={() => {
        if (!busy) finishClose()
      }}
    >
      <button
        type="button"
        className="close"
        aria-label="Đóng"
        disabled={busy}
        onClick={closeModal}
      >
        <X aria-hidden="true" />
      </button>

      <div className="cr-modal-head">
        <span className="cr-demo-badge">
          <FlaskConical size={13} aria-hidden="true" />
          Đối tác minh họa (Demo)
        </span>
        <h2 id="cr-booking-title">Đặt lịch tại {clinic.name}</h2>
        {clinic.address ? <p>{clinic.address}</p> : null}
      </div>

      {created ? (
        <div className="cr-modal-success" role="status">
          <h3>
            <Check size={19} aria-hidden="true" />
            Đã ghi nhận lịch hẹn minh họa
          </h3>
          <p>
            Mã lịch hẹn:{' '}
            <span className="cr-booking-code" translate="no">
              {created.id || created.booking_id || 'DEMO'}
            </span>
          </p>
          <p>
            <b>Dịch vụ:</b> {created.service || service}
            <br />
            <b>Khung giờ:</b> {created.slot || `${date} · ${timeSlot}`}
            {scanId && attachSummary ? (
              <>
                <br />
                <b>Phiếu tóm tắt AI:</b> Đã đính kèm chỉ số tham khảo (không gửi ảnh gốc ngoài ý
                muốn).
              </>
            ) : null}
          </p>
          <p>
            Đây là lịch hẹn mô phỏng trong chế độ Demo; đối tác có thể xem trực tiếp trên Cổng Đối
            tác B2B.
          </p>
          <div className="cr-modal-actions">
            <button type="button" className="primary" onClick={closeModal}>
              Hoàn tất
            </button>
          </div>
        </div>
      ) : (
        <form className="cr-modal-form" onSubmit={handleSubmit}>
          <small className="cr-required-note">Các mục đánh dấu * là thông tin bắt buộc.</small>
          <label className="cr-modal-field">
            <span>
              Họ và tên <span aria-hidden="true">*</span>
            </span>
            <input
              type="text"
              name="patient_name"
              autoComplete="name"
              required
              minLength={2}
              maxLength={80}
              placeholder="Ví dụ: Nguyễn Minh Anh…"
              value={patientName}
              onChange={(e) => setPatientName(e.target.value)}
              disabled={busy}
            />
          </label>

          <label className="cr-modal-field">
            <span>
              Số điện thoại hoặc Zalo <span aria-hidden="true">*</span>
            </span>
            <input
              type="tel"
              name="contact"
              inputMode="tel"
              autoComplete="tel"
              required
              minLength={4}
              maxLength={40}
              placeholder="Ví dụ: 0901 234 567…"
              value={contact}
              onChange={(e) => setContact(e.target.value)}
              disabled={busy}
            />
          </label>

          <label className="cr-modal-field">
            Dịch vụ mong muốn
            <select
              name="service"
              value={service}
              onChange={(e) => setService(e.target.value)}
              disabled={busy}
            >
              {services.map((svc) => (
                <option key={svc} value={svc}>
                  {svc}
                </option>
              ))}
            </select>
          </label>

          <div className="cr-modal-row">
            <label className="cr-modal-field">
              Ngày dự kiến
              <input
                type="date"
                name="date"
                min={today}
                value={date}
                onChange={(e) => setDate(e.target.value)}
                disabled={busy}
              />
            </label>
            <label className="cr-modal-field">
              Khung giờ
              <select
                name="slot"
                value={timeSlot}
                onChange={(e) => setTimeSlot(e.target.value)}
                disabled={busy}
              >
                {slots.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <label className="cr-modal-field">
            Ghi chú thêm (không bắt buộc)
            <textarea
              name="note"
              autoComplete="off"
              rows={2}
              maxLength={300}
              placeholder="Ví dụ: muốn mang theo sản phẩm đang dùng để bác sĩ xem giúp…"
              value={note}
              onChange={(e) => setNote(e.target.value)}
              disabled={busy}
            />
          </label>

          {scanId ? (
            <label className="cr-modal-attach">
              <input
                type="checkbox"
                checked={attachSummary}
                disabled={busy}
                onChange={(e) => setAttachSummary(e.target.checked)}
              />
              <span>
                <b>Đính kèm Phiếu tóm tắt AI</b> — chỉ gửi tóm tắt số lượng tổn thương, mức độ ước
                tính và cảnh báo an toàn để bác sĩ/dược sĩ tham khảo nhanh (không tự gửi ảnh khuôn
                mặt).
              </span>
            </label>
          ) : null}

          {error ? (
            <p className="error" role="alert">
              {error}
            </p>
          ) : null}

          <div className="cr-modal-actions">
            <button type="button" className="secondary" disabled={busy} onClick={closeModal}>
              Để sau
            </button>
            <button type="submit" className="primary" disabled={busy}>
              {busy ? (
                <>
                  <LoaderCircle size={17} className="spin-icon" aria-hidden="true" />
                  Đang đặt lịch…
                </>
              ) : (
                <>
                  <CalendarClock size={17} aria-hidden="true" />
                  Xác nhận đặt lịch (Demo)
                </>
              )}
            </button>
          </div>
        </form>
      )}
    </dialog>
  )
}

export function ClinicCard({ clinic, priority = false, onBook }) {
  const services = normalizeServices(clinic).slice(0, 3)
  return (
    <article className={`cr-clinic-card${priority ? ' is-priority' : ''}`}>
      <div className="cr-clinic-head">
        <div className="cr-clinic-name">
          {clinic.type === 'pharmacy' ? (
            <Building2 size={18} aria-hidden="true" />
          ) : (
            <Stethoscope size={18} aria-hidden="true" />
          )}
          <span>{clinic.name}</span>
        </div>
        <span className="cr-mini-demo">Demo</span>
      </div>

      {clinic.tagline ? <p className="cr-clinic-tagline">{clinic.tagline}</p> : null}

      <div className="cr-clinic-info">
        {clinic.doctor_lead ? (
          <span>
            <Stethoscope size={15} aria-hidden="true" />
            {clinic.doctor_lead}
          </span>
        ) : null}
        {clinic.address ? (
          <span>
            <MapPin size={15} aria-hidden="true" />
            {clinic.address}
          </span>
        ) : null}
        {clinic.hours ? (
          <span>
            <Clock size={15} aria-hidden="true" />
            {clinic.hours}
          </span>
        ) : null}
        {clinic.phone ? (
          <span>
            <Phone size={15} aria-hidden="true" />
            {clinic.phone}
          </span>
        ) : null}
      </div>

      {services.length > 0 ? (
        <div className="cr-clinic-services">
          {services.map((svc) => (
            <span key={svc}>{svc}</span>
          ))}
        </div>
      ) : null}

      <button type="button" className="primary" onClick={() => onBook?.(clinic)}>
        <CalendarClock size={17} aria-hidden="true" />
        Đặt lịch khám / tư vấn (Demo)
      </button>
    </article>
  )
}

function renderActiveItem(item, index) {
  if (typeof item === 'string') {
    return (
      <div key={`${item}-${index}`} className="cr-active-item">
        <strong>{item}</strong>
      </div>
    )
  }
  const title = item?.name || item?.label || item?.active || ''
  const role = item?.role || item?.purpose || ''
  const desc = item?.note || item?.description || ''
  if (!title && !role && !desc) return null
  return (
    <div key={title || index} className="cr-active-item">
      {title ? <strong>{title}</strong> : null}
      {role ? <span className="cr-active-role">{role}</span> : null}
      {desc ? <span>{desc}</span> : null}
    </div>
  )
}

function renderPostAcneNote(note) {
  if (!note) return null
  if (typeof note === 'string') {
    return (
      <div className="cr-postacne">
        <Sparkles size={18} aria-hidden="true" />
        <div>
          <strong>Định hướng vết thâm sau mụn (PIE / PIH)</strong>
          <p>{note}</p>
        </div>
      </div>
    )
  }
  const text = note.summary || note.text || note.message || ''
  const pie = note.pie_note || note.pie_tip || ''
  const pih = note.pih_note || note.pih_tip || ''
  if (!text && !pie && !pih) return null
  return (
    <div className="cr-postacne">
      <Sparkles size={18} aria-hidden="true" />
      <div>
        <strong>Định hướng vết thâm sau mụn (PIE / PIH)</strong>
        {text ? <p>{text}</p> : null}
        {pie ? <p>Thâm đỏ (PIE): {pie}</p> : null}
        {pih ? <p>Thâm nâu (PIH): {pih}</p> : null}
      </div>
    </div>
  )
}

export default function CareRecommendations({ api, scanId, revision, demo = false }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [reloadTick, setReloadTick] = useState(0)
  const [bookingClinic, setBookingClinic] = useState(null)

  useEffect(() => {
    if (!api || !scanId) return
    const controller = new AbortController()
    setLoading(true)
    setError('')
    api('/api/scans/' + encodeURIComponent(scanId) + '/recommendations', {
      signal: controller.signal,
    })
      .then((res) => {
        if (!controller.signal.aborted) {
          setData(res)
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setError(err.message || 'Không tải được gợi ý chăm sóc và phòng khám.')
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      })
    return () => controller.abort()
  }, [api, scanId, revision, reloadTick])

  if (!scanId) return null

  const locked = Boolean(data?.locked)
  const lockHigh = ['high', 'critical', 'urgent', 'danger', 'red'].includes(
    String(data?.lock_severity || '').toLowerCase(),
  )
  const products = Array.isArray(data?.products) ? data.products : []
  const clinics = Array.isArray(data?.clinics) ? data.clinics : []
  const actives = Array.isArray(data?.reference_actives) ? data.reference_actives : []

  return (
    <section
      className="panel cr-section"
      aria-label="Định hướng chăm sóc hai lớp an toàn và phòng khám"
    >
      <div className="cr-header">
        <div>
          <h2>Định hướng chăm sóc &amp; Phòng khám</h2>
          <p>
            Áp dụng cơ chế 2 lớp an toàn: tự động khóa gợi ý mỹ phẩm khi có cờ đỏ lâm sàng và chỉ
            hiển thị sản phẩm chăm sóc không kê đơn đạt kiểm duyệt 4 trụ cột.
          </p>
        </div>
        <span className="cr-demo-badge">
          <FlaskConical size={14} aria-hidden="true" />
          Đối tác &amp; sản phẩm minh họa (Demo)
          {demo ? ' · Phiên mẫu' : ''}
        </span>
      </div>

      {loading && !data ? (
        <div className="cr-loading" role="status">
          <LoaderCircle size={18} className="spin-icon" aria-hidden="true" />
          Đang tổng hợp gợi ý chăm sóc an toàn…
        </div>
      ) : null}

      {error ? (
        <div className="cr-error-box" role="alert">
          <span>{error}</span>
          <button type="button" className="secondary" onClick={() => setReloadTick((n) => n + 1)}>
            <RefreshCw size={15} aria-hidden="true" />
            Thử tải lại
          </button>
        </div>
      ) : null}

      {data ? (
        <>
          {locked ? (
            <>
              <div
                className={`cr-lock-banner${lockHigh ? ' is-high' : ''}`}
                role="alert"
                aria-label="Cổng Khóa An toàn"
              >
                {lockHigh ? (
                  <ShieldAlert size={24} aria-hidden="true" />
                ) : (
                  <Lock size={22} aria-hidden="true" />
                )}
                <div className="cr-lock-body">
                  <h3>Cổng Khóa An toàn đã kích hoạt</h3>
                  <p>
                    {data.lock_reason ||
                      'Tình trạng hiện tại có dấu hiệu cần bác sĩ da liễu thăm khám trực tiếp trước khi tự chọn sản phẩm.'}
                  </p>
                  <span className="cr-lock-sub">
                    Hệ thống đã tạm ẩn toàn bộ gợi ý mỹ phẩm chăm sóc để đảm bảo an toàn và ưu tiên
                    kết nối phòng khám da liễu bên dưới.
                  </span>
                </div>
              </div>

              {clinics.length > 0 ? (
                <div className="cr-group">
                  <div className="cr-group-title">
                    <h3>Phòng khám Da liễu uy tín (Demo)</h3>
                  </div>
                  <div className="cr-clinic-grid">
                    {clinics.map((clinic) => (
                      <ClinicCard
                        key={clinic.id || clinic.name}
                        clinic={clinic}
                        priority
                        onBook={setBookingClinic}
                      />
                    ))}
                  </div>
                </div>
              ) : null}
            </>
          ) : (
            <>
              {data.summary ? <p className="vb-summary">{data.summary}</p> : null}

              {renderPostAcneNote(data.post_acne_note)}

              {products.length > 0 ? (
                <div className="cr-group">
                  <div className="cr-group-title">
                    <h3>Sản phẩm chăm sóc không kê đơn đã kiểm duyệt (Demo)</h3>
                  </div>
                  <div className="cr-product-grid">
                    {products.map((product) => {
                      const catLabel =
                        product.category_label || CATEGORY_LABELS[product.category] || 'Chăm sóc da'
                      const whyMatch =
                        product.why_match || product.match_reason || product.summary || ''
                      const priceHint =
                        product.price_hint || product.price_range || product.price || ''
                      return (
                        <article key={product.id || product.name} className="cr-product-card">
                          <div className="cr-product-meta">
                            <span className="cr-cat-tag">{catLabel}</span>
                            <span className="cr-mini-demo">Sản phẩm minh họa (Demo)</span>
                          </div>
                          <div className="cr-product-name">{product.name}</div>
                          {product.brand ? (
                            <div className="cr-product-brand">{product.brand}</div>
                          ) : null}
                          <VettingBadge vetting={product.vetting} compact expandable />
                          {whyMatch ? <div className="cr-why-match">{whyMatch}</div> : null}
                          <div className="cr-product-foot">
                            <span>Chăm sóc không kê đơn</span>
                            {priceHint ? <span className="cr-price">{priceHint}</span> : null}
                          </div>
                        </article>
                      )
                    })}
                  </div>
                </div>
              ) : null}

              {actives.length > 0 ? (
                <div className="cr-actives-strip">
                  <div className="cr-actives-head">
                    <h3>Hoạt chất tham khảo để hỏi bác sĩ/dược sĩ</h3>
                    <p>
                      Chỉ mang tính cung cấp kiến thức nền để trao đổi cùng chuyên môn, không phải
                      đơn thuốc hay hướng dẫn liều dùng.
                    </p>
                  </div>
                  <div className="cr-actives-list">
                    {actives.map((item, idx) => renderActiveItem(item, idx))}
                  </div>
                </div>
              ) : null}

              {clinics.length > 0 ? (
                <div className="cr-group">
                  <div className="cr-group-title">
                    <h3>Phòng khám Da liễu &amp; Đối tác tư vấn (Demo)</h3>
                  </div>
                  <div className="cr-clinic-grid">
                    {clinics.map((clinic) => (
                      <ClinicCard
                        key={clinic.id || clinic.name}
                        clinic={clinic}
                        onBook={setBookingClinic}
                      />
                    ))}
                  </div>
                </div>
              ) : null}
            </>
          )}

          <small className="cr-disclaimer">
            {data.disclaimer ||
              'Danh sách sản phẩm và phòng khám chỉ mang tính minh họa (Demo), không thay thế chỉ định y khoa trực tiếp của bác sĩ da liễu.'}
          </small>
        </>
      ) : null}

      {bookingClinic ? (
        <ClinicBookingModal
          api={api}
          clinic={bookingClinic}
          scanId={scanId}
          source="b2c"
          onClose={() => setBookingClinic(null)}
        />
      ) : null}
    </section>
  )
}
