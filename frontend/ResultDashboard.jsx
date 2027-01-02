import React from 'react'
import { ArrowRight, MessageCircle, ShieldAlert } from 'lucide-react'
import ScanPhoto from './ScanPhoto'
import FaceHeatmap, { REGION_NAMES } from './FaceHeatmap'
import { VIEWS, total } from './views'
import './shield.css'

export const SEVERITY_ORDER = ['nhe', 'trung_binh', 'nang', 'rat_nang']

export const SEVERITY_LABELS = {
  nhe: 'Nhẹ',
  trung_binh: 'Trung bình',
  nang: 'Nặng',
  rat_nang: 'Rất nặng',
}

export const ACNE_TYPE_LABELS = {
  mun_trung_ca: 'Mụn trứng cá',
  mun_nam: 'Mụn nấm',
  viem_nang_long: 'Viêm nang lông',
  mun_corticoid: 'Mụn liên quan corticoid',
  rosacea: 'Rosacea',
  mun_ke: 'Mụn kê',
  mun_thit: 'Mụn thịt',
  mun_coc: 'Mụn cóc',
  khac: 'Khác',
}

const EMPTY_NOTES = []

function severitySummary(severity, severitySet) {
  const main = SEVERITY_LABELS[severity] || severity
  const set = (severitySet || []).filter((k) => SEVERITY_LABELS[k])
  if (set.length > 1) {
    const ordered = SEVERITY_ORDER.filter((k) => set.includes(k))
    const low = SEVERITY_LABELS[ordered[0]]
    const high = SEVERITY_LABELS[ordered[ordered.length - 1]]
    return `Mức độ ước tính ở khoảng ${main}, có thể dao động từ ${low} đến ${high} tùy ánh sáng và góc chụp.`
  }
  return `Mức độ ước tính từ ảnh hiện ở nhóm ${main}.`
}

function Probabilities({ items }) {
  return items.map(({ id, name, prob }) => (
    <div className="probability" key={id}>
      <span>{name}</span>
      <b className="tabular-nums">{Math.round(prob * 100)}%</b>
      <progress aria-label={name} value={prob} max={1} />
    </div>
  ))
}

const ResultDashboard = React.memo(function ResultDashboard({
  visitId,
  vision,
  createdAt,
  width,
  height,
  notes = EMPTY_NOTES,
  context = EMPTY_NOTES,
  navigate,
  demo = false,
  done = false,
  onJumpToChat,
}) {
  const activeCount = total(vision)
  const darkSpotCount = vision.dark_spots?.length || 0
  const postAcne = vision.post_acne_breakdown
  const hasPostAcneBreakdown =
    Boolean(postAcne) && (postAcne.pie_red != null || postAcne.pih_brown != null)
  const barrierAlert = vision.skin_barrier_alert
  const showBarrierAlert = Boolean(barrierAlert?.level && barrierAlert.level !== 'binh_thuong')
  const viewCount = VIEWS.filter(
    ([key]) => key === 'chinh_dien' || Boolean(vision.views?.[key]),
  ).length
  const severitySet = vision.severity_set ?? []
  const predictions = Object.entries(vision.acne_type_probs ?? {})
    .filter(([, p]) => p >= 0.05)
    .sort((a, b) => b[1] - a[1])
    .map(([id, prob]) => ({ id, name: ACNE_TYPE_LABELS[id] || id, prob }))

  const formattedDate = createdAt
    ? new Date(createdAt).toLocaleString('vi-VN', {
        day: '2-digit',
        month: '2-digit',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
    : ''

  return (
    <aside className="summary panel rd-panel" aria-label="Tóm tắt kết quả phân tích">
      <div className="rd-top">
        <div>
          <span className="rd-stamp tabular-nums">{formattedDate}</span>
          {demo && <span className="rd-demo-tag">Dữ liệu minh họa</span>}
        </div>
        {onJumpToChat && (
          <button type="button" className="rd-jump" onClick={onJumpToChat}>
            <MessageCircle size={16} aria-hidden="true" />
            {done ? 'Xem nhận định' : 'Trả lời trợ lý'}
          </button>
        )}
      </div>

      <div className="rd-stats" aria-label="Tổng quan số lượng">
        <div className="rd-stat rd-stat-active">
          <span className="rd-stat-label">Mụn hoạt động</span>
          <strong className="rd-stat-value tabular-nums">{activeCount} tổn thương</strong>
          <small>
            {viewCount > 1
              ? `Gộp từ ${viewCount} góc chụp, không đếm trùng vùng.`
              : 'Đếm trên ảnh chính diện đã lưu.'}
          </small>
        </div>
        <div className="rd-stat rd-stat-spots">
          <span className="rd-stat-label">Vết thâm sau mụn</span>
          <strong className="rd-stat-value tabular-nums">{darkSpotCount} vết thâm</strong>
          {hasPostAcneBreakdown && (
            <div className="rd-post-acne tabular-nums">
              <span className="rd-pa-pie">
                <i aria-hidden="true" />
                Thâm đỏ PIE: <b>{postAcne.pie_red ?? 0}</b>
              </span>
              <span className="rd-pa-sep" aria-hidden="true">
                ·
              </span>
              <span className="rd-pa-pih">
                <i aria-hidden="true" />
                Thâm nâu PIH: <b>{postAcne.pih_brown ?? 0}</b>
              </span>
            </div>
          )}
          <small>Không phải mụn viêm mới · Hiện đếm trên ảnh chính.</small>
        </div>
      </div>

      {showBarrierAlert && (
        <div
          className={`rd-barrier-alert is-${barrierAlert.level}`}
          role="note"
          aria-label="Lưu ý hàng rào da tham khảo"
        >
          <ShieldAlert size={17} aria-hidden="true" />
          <div>
            <strong>
              {barrierAlert.level === 'nghi_kich_ung'
                ? 'Lưu ý hàng rào da nghi kích ứng (tham khảo)'
                : 'Lưu ý nền da nhạy cảm (tham khảo)'}
            </strong>
            <p>
              {barrierAlert.note ||
                'Vùng da nền có dấu hiệu đỏ lan tỏa nhẹ; ưu tiên chăm sóc dịu nhẹ và tránh sản phẩm bào mòn.'}
            </p>
          </div>
        </div>
      )}

      {activeCount > 0 && vision.severity && (
        <section className="rd-severity" aria-label="Mức độ ước tính">
          <div className="rd-severity-head">
            <span>Mức độ ước tính</span>
            <b className={`rd-sev-badge sev-${vision.severity}`}>
              {SEVERITY_LABELS[vision.severity] || vision.severity}
            </b>
          </div>
          <div
            className="rd-sev-scale"
            role="img"
            aria-label={`Thang 4 mức độ: hiện ước tính ${SEVERITY_LABELS[vision.severity] || vision.severity}`}
          >
            {SEVERITY_ORDER.map((lvl) => {
              const isMain = vision.severity === lvl
              const inRange = severitySet.length > 1 && severitySet.includes(lvl)
              return (
                <span
                  key={lvl}
                  className={`rd-sev-step${isMain ? ' is-main' : ''}${inRange ? ' is-range' : ''}`}
                >
                  <i aria-hidden="true" />
                  <span>{SEVERITY_LABELS[lvl]}</span>
                </span>
              )
            })}
          </div>
          <p className="rd-sev-desc">{severitySummary(vision.severity, severitySet)}</p>
        </section>
      )}

      <div className="rd-photo-block">
        <ScanPhoto
          visitId={visitId}
          vision={vision}
          width={width}
          height={height}
          createdAt={createdAt}
          embedded
        />
      </div>

      {vision.face_detected !== false ? (
        <section className="rd-block" aria-label="Phân bố theo 5 vùng khuôn mặt">
          <h2 className="rd-block-title">Phân bố 5 vùng mặt</h2>
          <FaceHeatmap mode="count" counts={vision.counts_by_region} />
          <details className="rd-details">
            <summary>Chi tiết theo vùng mặt</summary>
            {Object.entries(vision.counts_by_region ?? {}).map(([key, n]) => (
              <div key={key} className="tally">
                <span>{REGION_NAMES[key] || key}</span>
                <b className="tabular-nums">{n}</b>
              </div>
            ))}
          </details>
        </section>
      ) : (
        <p className="rd-muted-note">
          Ảnh cận cảnh chưa thấy đủ toàn bộ khuôn mặt nên chưa phân bố theo 5 vùng.
        </p>
      )}

      {activeCount > 0 && predictions.length > 0 && (
        <section className="rd-block">
          <details className="rd-details" open={predictions.length <= 3}>
            <summary>Gợi ý ban đầu từ ảnh</summary>
            {predictions.length > 1 && predictions[0].prob < 0.8 && (
              <p className="rd-plain-note">
                Chỉ dựa vào ảnh chưa đủ để kết luận một loại duy nhất — trả lời vài câu hỏi bên cạnh
                để thu hẹp khả năng phù hợp hơn.
              </p>
            )}
            <Probabilities items={predictions} />
          </details>
        </section>
      )}

      {context.length > 0 && (
        <section className="rd-block">
          <details className="rd-details">
            <summary>Thông tin bạn đã cung cấp</summary>
            {context.map((n) => (
              <div key={n.id} className="tally">
                <span>{n.label}</span>
                <b>{n.value_label}</b>
              </div>
            ))}
          </details>
        </section>
      )}

      {notes.length > 0 && (
        <section className="rd-block">
          <details className="rd-details" open>
            <summary>Thông tin đã xác nhận</summary>
            {notes.map((n) => (
              <div key={n.id} className="tally">
                <span>{n.label}</span>
                <b>{n.value_label}</b>
              </div>
            ))}
          </details>
        </section>
      )}

      <small className="rd-disclaimer">
        {vision.disclaimer ||
          'Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ da liễu.'}
      </small>
      <button type="button" onClick={() => navigate?.('history')} className="secondary">
        Xem theo dõi <ArrowRight size={18} aria-hidden="true" />
      </button>
    </aside>
  )
})

export default ResultDashboard
