import React, { useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  Camera,
  CircleAlert,
  CircleCheck,
  FlaskConical,
  ImageUp,
  LoaderCircle,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react'
import VettingBadge from './VettingBadge'
import { CATEGORY_LABELS, ClinicBookingModal, ClinicCard } from './CareRecommendations'
import { ACNE_TYPE_LABELS, SEVERITY_LABELS } from './ResultDashboard'
import './shield.css'

const CATEGORY_OPTIONS = [
  ['sua_rua_mat', 'Sữa rửa mặt'],
  ['sua_tam', 'Sữa tắm dịu nhẹ'],
  ['duong_am', 'Kem / Gel dưỡng ẩm'],
  ['chong_nang', 'Kem chống nắng'],
  ['cham_mun_diu_nhe', 'Gel chấm dịu nhẹ'],
  ['serum_kem_duong', 'Serum / Kem bôi quảng cáo'],
  ['khac', 'Sản phẩm khác'],
]

const EMPTY_FORM = {
  name: '',
  category: 'sua_rua_mat',
  ingredients: '',
  claims: '',
  manufacturer: '',
  registration_number: '',
  cgmp_certified: false,
  packaging_complete: true,
  has_inci_label: true,
  has_expiry_lot: true,
  has_vn_sublabel: true,
  sealed_packaging: true,
}

const VERDICT_FALLBACK = {
  phu_hop: 'Phù hợp để tham khảo',
  than_trong: 'Cần thận trọng khi dùng',
  khong_phu_hop: 'Không phù hợp với làn da hiện tại',
  can_bac_si: 'Nên mang sản phẩm hỏi bác sĩ da liễu',
  chua_co_anh_da: 'Chưa có ảnh phân tích da để đối chiếu',
}

function presetBadgeMeta(preset) {
  const id = String(preset?.id || '').toLowerCase()
  const fallback =
    id.includes('kem_tron') || id.includes('quack') || id.includes('fail')
      ? { cls: 'is-danger', text: 'Mẫu nguy cơ cao' }
      : id.includes('malassezia') || id.includes('nam') || id.includes('warn')
        ? { cls: 'is-warn', text: 'Mẫu cần thận trọng' }
        : { cls: 'is-clean', text: 'Mẫu đạt chuẩn' }
  return { cls: fallback.cls, text: preset?.badge || fallback.text }
}

export function extractPresetForm(preset) {
  const p = preset?.payload || preset || {}
  const packagingComplete = typeof p.packaging_complete === 'boolean' ? p.packaging_complete : true
  return {
    name: p.name || p.product_name || preset?.name || preset?.title || '',
    category: p.category || 'sua_rua_mat',
    ingredients: Array.isArray(p.ingredients)
      ? p.ingredients.join(', ')
      : String(p.ingredients || ''),
    claims: Array.isArray(p.claims) ? p.claims.join('. ') : String(p.claims || p.description || ''),
    manufacturer: p.manufacturer || '',
    registration_number: p.registration_number || p.registration_no || p.cbmp || '',
    cgmp_certified: Boolean(p.cgmp_certified),
    packaging_complete: packagingComplete,
    has_inci_label: typeof p.has_inci_label === 'boolean' ? p.has_inci_label : packagingComplete,
    has_expiry_lot: typeof p.has_expiry_lot === 'boolean' ? p.has_expiry_lot : packagingComplete,
    has_vn_sublabel: typeof p.has_vn_sublabel === 'boolean' ? p.has_vn_sublabel : packagingComplete,
    sealed_packaging:
      typeof p.sealed_packaging === 'boolean' ? p.sealed_packaging : packagingComplete,
  }
}

export function resolveSkinContextSummary(skinCtx) {
  if (!skinCtx) return ''
  const topKey = skinCtx.top_type || skinCtx.top_acne_type
  const typeText = skinCtx.top_type_label || (topKey ? ACNE_TYPE_LABELS[topKey] || topKey : '')
  const sevText =
    skinCtx.severity_label ||
    (skinCtx.severity ? SEVERITY_LABELS[skinCtx.severity] || skinCtx.severity : '')
  return [typeText, sevText].filter(Boolean).join(' · ')
}

export default function ProductShield({ api, navigate, latestScanId = null, demo = false }) {
  const [presets, setPresets] = useState([])
  const [presetsStatus, setPresetsStatus] = useState('loading') // loading | ready | error
  const [presetsRetry, setPresetsRetry] = useState(0)
  const [activePresetId, setActivePresetId] = useState('')
  const [form, setForm] = useState(EMPTY_FORM)
  const [inputSource, setInputSource] = useState('manual')
  const [extractedText, setExtractedText] = useState('')

  const [photoFile, setPhotoFile] = useState(null)
  const [photoPreview, setPhotoPreview] = useState('')
  const [ocrBusy, setOcrBusy] = useState(false)
  const [ocrInfo, setOcrInfo] = useState(null) // { ok, message, rawText }
  const [dragging, setDragging] = useState(false)

  const [analyzing, setAnalyzing] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [resultSeq, setResultSeq] = useState(0)
  const [liveStatus, setLiveStatus] = useState('')
  const [bookingClinic, setBookingClinic] = useState(null)

  const fileInputRef = useRef(null)
  const cameraInputRef = useRef(null)
  const resultRef = useRef(null)
  const resultHeadingRef = useRef(null)
  const ocrAbortRef = useRef(null)
  const analyzeAbortRef = useRef(null)
  const reqSeqRef = useRef(0)

  useEffect(() => {
    return () => {
      reqSeqRef.current++
      ocrAbortRef.current?.abort()
      analyzeAbortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    if (!api) return
    const controller = new AbortController()
    setPresetsStatus('loading')
    api('/api/products/presets', { signal: controller.signal })
      .then((res) => {
        if (controller.signal.aborted) return
        const list = Array.isArray(res) ? res : Array.isArray(res?.presets) ? res.presets : []
        setPresets(list)
        setPresetsStatus('ready')
      })
      .catch(() => {
        if (!controller.signal.aborted) setPresetsStatus('error')
      })
    return () => controller.abort()
  }, [api, presetsRetry])

  useEffect(() => {
    if (!photoFile) {
      setPhotoPreview('')
      return
    }
    const url = URL.createObjectURL(photoFile)
    setPhotoPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [photoFile])

  function updateField(key, value) {
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  function applyPreset(preset) {
    reqSeqRef.current++
    ocrAbortRef.current?.abort()
    analyzeAbortRef.current?.abort()
    setOcrBusy(false)
    setAnalyzing(false)
    const next = extractPresetForm(preset)
    setActivePresetId(preset.id || preset.label || next.name)
    setForm(next)
    setInputSource('preset')
    setExtractedText('')
    setOcrInfo({
      ok: true,
      message: `Đã điền mẫu thử “${preset.label || preset.title || next.name}”. Bạn có thể sửa nội dung rồi bấm Đánh giá an toàn & độ hợp da.`,
      rawText: '',
    })
    setError('')
    setResult(null)
    setLiveStatus('')
  }

  function clearPhoto() {
    reqSeqRef.current++
    ocrAbortRef.current?.abort()
    setOcrBusy(false)
    setPhotoFile(null)
    setOcrInfo(null)
    setExtractedText('')
    if (inputSource === 'ocr') setInputSource('manual')
  }

  function resetAll() {
    reqSeqRef.current++
    ocrAbortRef.current?.abort()
    analyzeAbortRef.current?.abort()
    setOcrBusy(false)
    setAnalyzing(false)
    setPhotoFile(null)
    setOcrInfo(null)
    setExtractedText('')
    setActivePresetId('')
    setForm(EMPTY_FORM)
    setInputSource('manual')
    setError('')
    setResult(null)
    setLiveStatus('')
  }

  async function inspectImage(file) {
    if (!file || ocrBusy) return
    const seq = ++reqSeqRef.current
    ocrAbortRef.current?.abort()
    const controller = new AbortController()
    ocrAbortRef.current = controller

    setPhotoFile(file)
    setActivePresetId('')
    setOcrBusy(true)
    setOcrInfo(null)
    setError('')
    try {
      const data = new FormData()
      data.append('image', file)
      const res = await api('/api/products/inspect-image', {
        method: 'POST',
        body: data,
        signal: controller.signal,
      })
      if (controller.signal.aborted || seq !== reqSeqRef.current) return
      const raw = res?.extracted_text || ''
      setExtractedText(raw)
      if (res?.ocr_available) {
        setInputSource('ocr')
        setForm((prev) => ({
          ...prev,
          name: res.suggested_name || prev.name,
          ingredients: res.suggested_ingredients || prev.ingredients,
          claims: res.suggested_claims || raw || prev.claims,
        }))
        setOcrInfo({
          ok: true,
          message: raw
            ? 'Đã trích xuất chữ từ ảnh. Hãy kiểm tra và chỉnh lại các từ mờ trước khi đánh giá.'
            : 'Đã đọc ảnh nhưng chưa nhận rõ chữ. Bạn có thể gõ bổ sung trực tiếp vào khung bên cạnh.',
          rawText: raw,
        })
      } else {
        setInputSource('manual')
        setOcrInfo({
          ok: false,
          message:
            res?.warning ||
            'Máy chủ cục bộ chưa bật trình đọc chữ trên ảnh. Bạn có thể dán nhanh chữ trên bao bì hoặc chọn 1 trong 3 mẫu demo bên dưới.',
          rawText: '',
        })
      }
    } catch (err) {
      if (controller.signal.aborted || seq !== reqSeqRef.current) return
      setPhotoFile(null)
      setPhotoPreview('')
      setExtractedText('')
      if (inputSource === 'ocr') setInputSource('manual')
      setOcrInfo({
        ok: false,
        message:
          err.message ||
          'Chưa trích xuất được chữ từ ảnh này. Bạn vẫn có thể nhập hoặc dán thành phần ở biểu mẫu bên cạnh.',
        rawText: '',
      })
    } finally {
      if (!controller.signal.aborted && seq === reqSeqRef.current) {
        setOcrBusy(false)
      }
    }
  }

  async function handleAnalyze(e) {
    e.preventDefault()
    if (analyzing) return
    if (!form.name.trim() && !form.ingredients.trim() && !form.claims.trim()) {
      setError(
        'Vui lòng nhập ít nhất tên sản phẩm, bảng thành phần hoặc lời quảng cáo để kiểm tra.',
      )
      return
    }
    const seq = ++reqSeqRef.current
    analyzeAbortRef.current?.abort()
    const controller = new AbortController()
    analyzeAbortRef.current = controller

    setAnalyzing(true)
    setError('')
    try {
      const mfr = form.manufacturer.trim()
      const inferredCgmp = Boolean(form.cgmp_certified) || /\b(cgmp|gmp|iso\s*22716)\b/i.test(mfr)
      const payload = {
        name: form.name.trim() || 'Sản phẩm chưa đặt tên',
        category: form.category,
        ingredients: form.ingredients.trim(),
        claims: form.claims.trim(),
        manufacturer: mfr,
        registration_number: form.registration_number.trim(),
        cgmp_certified: inferredCgmp,
        packaging_complete: Boolean(form.packaging_complete),
        has_inci_label: Boolean(form.has_inci_label),
        has_expiry_lot: Boolean(form.has_expiry_lot),
        has_vn_sublabel: Boolean(form.has_vn_sublabel),
        sealed_packaging: Boolean(form.sealed_packaging),
        scan_id: latestScanId || null,
        source: inputSource,
        extracted_text: extractedText,
      }
      const res = await api('/api/products/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      })
      if (controller.signal.aborted || seq !== reqSeqRef.current) return
      setResult(res)
      setResultSeq((n) => n + 1)
      const vScore = Math.round(Number(res?.vetting?.score ?? 0))
      const vLabel =
        res?.compatibility?.verdict_label ||
        VERDICT_FALLBACK[res?.compatibility?.verdict] ||
        'Đã có kết quả kiểm duyệt'
      setLiveStatus(
        `Đã hoàn tất kiểm duyệt ${res?.product_name || payload.name}: ${vScore}/100 điểm · ${vLabel}.`,
      )
      requestAnimationFrame(() => {
        const reducedMotion =
          typeof window !== 'undefined' &&
          window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches
        resultRef.current?.scrollIntoView({
          behavior: reducedMotion ? 'auto' : 'smooth',
          block: 'start',
        })
        resultHeadingRef.current?.focus({ preventScroll: true })
      })
    } catch (err) {
      if (controller.signal.aborted || seq !== reqSeqRef.current) return
      setError(err.message || 'Không đánh giá được sản phẩm. Hãy thử lại.')
    } finally {
      if (!controller.signal.aborted && seq === reqSeqRef.current) {
        setAnalyzing(false)
      }
    }
  }

  const compatibility = result?.compatibility || null
  const verdict = compatibility?.verdict || 'chua_co_anh_da'
  const verdictLabel =
    compatibility?.verdict_label || VERDICT_FALLBACK[verdict] || 'Đánh giá tương thích'
  const compatReasons = Array.isArray(compatibility?.reasons) ? compatibility.reasons : []
  const alternatives = Array.isArray(result?.alternatives) ? result.alternatives : []
  const clinics = Array.isArray(result?.clinics) ? result.clinics : []
  const skinCtx = result?.skin_context || null
  const hasSkinCtx = Boolean(
    skinCtx?.has_scan ||
    skinCtx?.scan_id ||
    skinCtx?.severity ||
    skinCtx?.top_type ||
    skinCtx?.top_acne_type ||
    skinCtx?.top_type_label,
  )
  const skinCtxSummary = resolveSkinContextSummary(skinCtx)
  const skinCtxDemo = Boolean(skinCtx?.demo || demo)

  return (
    <section className="ps-page" aria-label="Soi sản phẩm và Lá chắn chống Kem Trộn">
      <header className="ps-hero">
        <span className="ps-hero-badge">
          <ShieldCheck size={16} aria-hidden="true" />
          Miễn phí không giới hạn · Bảo vệ cộng đồng
        </span>
        <h1>Soi sản phẩm &amp; Lá chắn chống Kem Trộn</h1>
        <p>
          Tải ảnh bao bì, mặt sau bảng thành phần INCI hoặc ảnh chụp màn hình bài quảng cáo
          Shopee/TikTok/Facebook để kiểm duyệt 4 trụ cột chống chất cấm và đối chiếu với làn da vừa
          chụp mà không trừ lượt phân tích ảnh hàng tuần.
        </p>
      </header>

      <div className="ps-workspace">
        <section className="panel ps-card" aria-label="Tải ảnh hoặc chọn mẫu minh họa">
          <div className="ps-card-head">
            <h2>1. Tải ảnh hoặc chọn mẫu thử</h2>
            <p>
              Hỗ trợ ảnh chụp bao bì, bảng thành phần hoặc ảnh chụp màn hình quảng cáo mỹ phẩm (JPG,
              PNG, WebP).
            </p>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            hidden
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) inspectImage(f)
              e.target.value = ''
            }}
          />
          <input
            ref={cameraInputRef}
            type="file"
            hidden
            accept="image/*"
            capture="environment"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) inspectImage(f)
              e.target.value = ''
            }}
          />

          <div
            className={`ps-dropzone${dragging ? ' is-dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragging(false)
              const f = e.dataTransfer.files?.[0]
              if (f) inspectImage(f)
            }}
          >
            <span className="ps-dropzone-icon" aria-hidden="true">
              <Upload size={22} />
            </span>
            <strong>Kéo thả ảnh bao bì hoặc ảnh chụp màn hình</strong>
            <span>
              Chụp mặt sau bảng thành phần INCI hoặc ảnh bài bán hàng Shopee, TikTok, Facebook.
            </span>
            <div className="ps-upload-actions">
              <button
                type="button"
                className="primary"
                disabled={ocrBusy}
                onClick={() => fileInputRef.current?.click()}
              >
                <ImageUp size={17} aria-hidden="true" />
                Chọn ảnh / chụp màn hình
              </button>
              <button
                type="button"
                className="secondary"
                disabled={ocrBusy}
                onClick={() => cameraInputRef.current?.click()}
              >
                <Camera size={17} aria-hidden="true" />
                Chụp bao bì
              </button>
            </div>
          </div>

          {photoFile && photoPreview ? (
            <div className="ps-preview-row">
              <img
                className="ps-preview-thumb"
                src={photoPreview}
                width={88}
                height={88}
                alt="Ảnh sản phẩm hoặc màn hình quảng cáo vừa tải lên"
                onError={() => {
                  setPhotoFile(null)
                  setPhotoPreview('')
                }}
              />
              <div className="ps-preview-meta">
                <span className="ps-preview-name">{photoFile.name}</span>
                <button
                  type="button"
                  className="ps-clear-btn"
                  disabled={ocrBusy}
                  onClick={clearPhoto}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                  Bỏ ảnh này
                </button>
              </div>
            </div>
          ) : null}

          {ocrBusy ? (
            <p className="busy" role="status">
              <LoaderCircle size={18} aria-hidden="true" />
              Đang trích xuất chữ từ ảnh…
            </p>
          ) : null}

          {ocrInfo ? (
            <div className={`ps-ocr-note ${ocrInfo.ok ? 'is-ok' : 'is-warn'}`} role="status">
              {ocrInfo.ok ? (
                <CircleCheck size={18} aria-hidden="true" />
              ) : (
                <CircleAlert size={18} aria-hidden="true" />
              )}
              <span>{ocrInfo.message}</span>
            </div>
          ) : null}

          {ocrInfo?.rawText ? (
            <details className="ps-ocr-raw">
              <summary>Xem nguyên văn chữ trích xuất từ ảnh</summary>
              <pre>{ocrInfo.rawText}</pre>
            </details>
          ) : null}

          <div className="ps-presets-block">
            <div className="ps-presets-title">
              <h3>Hoặc thử nhanh 1 chạm (Mẫu minh họa)</h3>
              <span className="cr-mini-demo">Demo</span>
            </div>
            {presets.length > 0 ? (
              <div className="ps-presets-list">
                {presets.map((preset) => {
                  const pid = preset.id || preset.label || preset.name
                  const badge = presetBadgeMeta(preset)
                  return (
                    <button
                      key={pid}
                      type="button"
                      className="ps-preset-btn"
                      aria-pressed={activePresetId === pid}
                      disabled={ocrBusy || analyzing}
                      onClick={() => applyPreset(preset)}
                    >
                      <span className="ps-preset-top">
                        <strong>{preset.label || preset.title || preset.name}</strong>
                        <span className={`ps-preset-tag ${badge.cls}`}>{badge.text}</span>
                      </span>
                      {preset.description || preset.summary ? (
                        <small>{preset.description || preset.summary}</small>
                      ) : null}
                    </button>
                  )
                })}
              </div>
            ) : presetsStatus === 'loading' ? (
              <p className="rd-muted-note">
                Đang tải danh sách mẫu thử nhanh… Bạn vẫn có thể tự nhập thông tin sản phẩm ở khung
                bên cạnh.
              </p>
            ) : (
              <div className="ps-presets-error">
                <span>
                  {presetsStatus === 'error'
                    ? 'Không tải được danh sách mẫu thử nhanh. Bạn vẫn có thể nhập hoặc dán thành phần ở khung bên cạnh.'
                    : 'Chưa có mẫu thử nhanh. Bạn có thể tự nhập hoặc dán thành phần ở khung bên cạnh.'}
                </span>
                {presetsStatus === 'error' ? (
                  <button
                    type="button"
                    className="ps-clear-btn"
                    onClick={() => setPresetsRetry((n) => n + 1)}
                  >
                    <RotateCcw size={14} aria-hidden="true" />
                    Thử tải lại
                  </button>
                ) : null}
              </div>
            )}
          </div>
        </section>

        <section className="panel ps-card" aria-label="Biểu mẫu xác nhận thông tin sản phẩm">
          <div className="ps-card-head">
            <h2>2. Kiểm tra thông tin &amp; đánh giá</h2>
            <p>
              Chỉnh lại những từ đọc mờ trên ảnh (nếu có) trước khi chạy kiểm duyệt 4 trụ cột và đối
              chiếu làn da.
            </p>
          </div>

          <form className="ps-form" onSubmit={handleAnalyze}>
            <div className="ps-form-row">
              <label className="ps-field">
                Tên sản phẩm
                <input
                  type="text"
                  name="product_name"
                  autoComplete="off"
                  maxLength={140}
                  placeholder="Ví dụ: Gel rửa mặt dịu nhẹ không xà phòng…"
                  value={form.name}
                  disabled={analyzing}
                  onChange={(e) => updateField('name', e.target.value)}
                />
              </label>

              <label className="ps-field">
                Danh mục sản phẩm
                <select
                  name="product_category"
                  value={form.category}
                  disabled={analyzing}
                  onChange={(e) => updateField('category', e.target.value)}
                >
                  {CATEGORY_OPTIONS.map(([val, label]) => (
                    <option key={val} value={val}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="ps-field">
              Bảng thành phần (INCI)
              <textarea
                name="ingredients"
                autoComplete="off"
                spellCheck={false}
                rows={4}
                maxLength={3000}
                placeholder="Dán hoặc chỉnh sửa danh sách thành phần, ví dụ: Aqua, Glycerin, Niacinamide, Panthenol…"
                value={form.ingredients}
                disabled={analyzing}
                onChange={(e) => updateField('ingredients', e.target.value)}
              />
              <small>
                Hệ thống tự phát hiện corticoid ẩn, thủy ngân, hydroquinone tự ý, dầu dễ nuôi nấm
                Malassezia và chất dễ gây kích ứng.
              </small>
            </label>

            <label className="ps-field">
              Nội dung quảng cáo / công dụng trên bao bì hoặc bài đăng
              <textarea
                name="claims"
                autoComplete="off"
                rows={3}
                maxLength={2000}
                placeholder="Ví dụ: Làm sạch dịu nhẹ hằng ngày… hoặc dán lời quảng cáo trên Shopee/TikTok/Facebook…"
                value={form.claims}
                disabled={analyzing}
                onChange={(e) => updateField('claims', e.target.value)}
              />
            </label>

            <div className="ps-form-row">
              <label className="ps-field">
                Nhà sản xuất / đơn vị công bố
                <input
                  type="text"
                  name="manufacturer"
                  autoComplete="off"
                  maxLength={140}
                  placeholder="Ví dụ: Công ty Dược Mỹ Phẩm đạt CGMP…"
                  value={form.manufacturer}
                  disabled={analyzing}
                  onChange={(e) => updateField('manufacturer', e.target.value)}
                />
              </label>

              <label className="ps-field">
                Số công bố mỹ phẩm (CBMP)
                <input
                  type="text"
                  name="registration_number"
                  autoComplete="off"
                  spellCheck={false}
                  maxLength={80}
                  placeholder="Ví dụ: DEMO-CBMP-001421/26/CBMP-HCM…"
                  value={form.registration_number}
                  disabled={analyzing}
                  onChange={(e) => updateField('registration_number', e.target.value)}
                />
              </label>
            </div>

            <label className="ps-checkbox">
              <input
                type="checkbox"
                checked={form.packaging_complete}
                disabled={analyzing}
                onChange={(e) => {
                  const checked = e.target.checked
                  setForm((prev) => ({
                    ...prev,
                    packaging_complete: checked,
                    has_inci_label: checked,
                    has_expiry_lot: checked,
                    has_vn_sublabel: checked,
                    sealed_packaging: checked,
                  }))
                }}
              />
              <span>
                Bao bì nguyên vẹn, niêm phong kín, ghi đầy đủ bảng thành phần INCI, hạn dùng, số lô
                và nhãn phụ tiếng Việt.
              </span>
            </label>

            {error ? (
              <p className="error" role="alert">
                {error}
              </p>
            ) : null}

            <div className="ps-form-actions">
              <button type="submit" className="primary" disabled={analyzing || ocrBusy}>
                {analyzing ? (
                  <>
                    <LoaderCircle size={18} className="spin-icon" aria-hidden="true" />
                    Đang đánh giá 4 trụ cột…
                  </>
                ) : (
                  <>
                    <ShieldCheck size={18} aria-hidden="true" />
                    Đánh giá an toàn &amp; độ hợp da
                  </>
                )}
              </button>
              <button
                type="button"
                className="secondary"
                disabled={analyzing || ocrBusy}
                onClick={resetAll}
              >
                <RotateCcw size={16} aria-hidden="true" />
                Làm mới
              </button>
            </div>
          </form>
        </section>
      </div>

      <p className="sr-only" role="status" aria-live="polite">
        {liveStatus}
      </p>

      {result ? (
        <div ref={resultRef} className="ps-results">
          <div className="ps-results-grid">
            <section className="panel ps-compat-card" aria-label="Kết quả kiểm duyệt 4 trụ cột">
              <div className="ps-compat-head">
                <h2 ref={resultHeadingRef} tabIndex={-1}>
                  Kết quả kiểm duyệt: {result.product_name || form.name || 'Sản phẩm đã nhập'}
                </h2>
              </div>
              <VettingBadge
                key={`${resultSeq}-${result.product_name || form.name || 'item'}`}
                vetting={result.vetting}
                expandable
                defaultExpanded
              />
            </section>

            <section
              className="panel ps-compat-card"
              aria-label="Đánh giá tương thích với làn da hiện tại"
            >
              <div className="ps-compat-head">
                <h2>Tương thích với làn da hiện tại</h2>
                <span className={`ps-verdict-pill is-${verdict}`}>{verdictLabel}</span>
              </div>

              {hasSkinCtx ? (
                <div className="ps-skin-ctx">
                  <strong>
                    Căn cứ từ lần chụp da gần nhất của bạn
                    {skinCtxDemo ? ' (Dữ liệu mẫu Demo)' : ''}:
                  </strong>
                  <span>{skinCtxSummary || 'Đã liên kết hồ sơ làn da gần nhất'}</span>
                </div>
              ) : null}

              {compatReasons.length > 0 ? (
                <ul className="ps-compat-list">
                  {compatReasons.map((reason, idx) => (
                    <li key={idx}>{reason}</li>
                  ))}
                </ul>
              ) : null}

              {compatibility?.advice ? (
                <div className="ps-compat-advice">{compatibility.advice}</div>
              ) : null}

              {verdict === 'chua_co_anh_da' ? (
                <div>
                  <button type="button" className="primary" onClick={() => navigate?.('capture')}>
                    <Sparkles size={17} aria-hidden="true" />
                    Chụp ảnh da để đối chiếu cá nhân hóa
                    <ArrowRight size={17} aria-hidden="true" />
                  </button>
                </div>
              ) : null}
            </section>
          </div>

          {alternatives.length > 0 ? (
            <section
              className="panel ps-section-block"
              aria-label="Sản phẩm thay thế đã kiểm duyệt"
            >
              <div className="ps-section-head">
                <h2>Sản phẩm thay thế đã kiểm duyệt (Demo)</h2>
                <span className="cr-demo-badge">
                  <FlaskConical size={14} aria-hidden="true" />
                  Sản phẩm minh họa (Demo)
                </span>
              </div>
              <div className="cr-product-grid">
                {alternatives.map((product) => {
                  const catLabel =
                    product.category_label || CATEGORY_LABELS[product.category] || 'Chăm sóc da'
                  const why = product.why_match || product.summary || product.description || ''
                  const priceHint = product.price_hint || product.price_range || product.price || ''
                  return (
                    <article key={product.id || product.name} className="cr-product-card">
                      <div className="cr-product-meta">
                        <span className="cr-cat-tag">{catLabel}</span>
                        <span className="cr-mini-demo">Demo</span>
                      </div>
                      <div className="cr-product-name">{product.name}</div>
                      {product.brand ? (
                        <div className="cr-product-brand">{product.brand}</div>
                      ) : null}
                      <VettingBadge vetting={product.vetting} compact expandable />
                      {why ? <div className="cr-why-match">{why}</div> : null}
                      <div className="cr-product-foot">
                        <span>Đạt chuẩn 4 trụ cột</span>
                        {priceHint ? <span className="cr-price">{priceHint}</span> : null}
                      </div>
                    </article>
                  )
                })}
              </div>
            </section>
          ) : null}

          {clinics.length > 0 ? (
            <section className="panel ps-section-block" aria-label="Đặt lịch Phòng khám Da liễu">
              <div className="ps-section-head">
                <h2>Đặt lịch Phòng khám Da liễu (Demo)</h2>
                <span className="cr-demo-badge">
                  <FlaskConical size={14} aria-hidden="true" />
                  Đối tác minh họa (Demo)
                </span>
              </div>
              <div className="cr-clinic-grid">
                {clinics.map((clinic) => (
                  <ClinicCard
                    key={clinic.id || clinic.name}
                    clinic={clinic}
                    priority={verdict === 'can_bac_si' || Boolean(result.vetting?.hard_fail)}
                    onBook={setBookingClinic}
                  />
                ))}
              </div>
            </section>
          ) : null}

          <small className="cr-disclaimer">
            {result.disclaimer ||
              'Kết quả đánh giá thành phần và đối chiếu da chỉ mang tính tham khảo giáo dục, không thay thế kiểm nghiệm phòng lab hay tư vấn trực tiếp của bác sĩ da liễu.'}
          </small>
        </div>
      ) : null}

      {bookingClinic ? (
        <ClinicBookingModal
          api={api}
          clinic={bookingClinic}
          scanId={latestScanId}
          source="b2c"
          onClose={() => setBookingClinic(null)}
        />
      ) : null}
    </section>
  )
}
