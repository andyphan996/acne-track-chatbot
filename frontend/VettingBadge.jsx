import React, { useId, useState } from 'react'
import {
  ShieldCheck,
  ShieldAlert,
  ShieldX,
  ChevronDown,
  ChevronUp,
  OctagonAlert,
} from 'lucide-react'
import './shield.css'

const STATUS_META = {
  dat: {
    prefix: 'Đạt',
    tone: 'vb-pass',
    Icon: ShieldCheck,
  },
  canh_bao: {
    prefix: 'Cảnh báo',
    tone: 'vb-warn',
    Icon: ShieldAlert,
  },
  tu_choi: {
    prefix: 'Từ chối',
    tone: 'vb-fail',
    Icon: ShieldX,
  },
}

const PILLAR_FALLBACK_NAMES = {
  ingredients: 'Thành phần nguyên liệu (INCI)',
  manufacturing: 'Sản xuất & nguồn gốc',
  packaging: 'Bao bì & nhãn phụ',
  claims: 'Trung thực mô tả & chống “lang băm”',
}

export function pillarStatus(pillar) {
  if (pillar.status === 'pass' || pillar.status === 'warn' || pillar.status === 'fail') {
    return pillar.status
  }
  const max = Number(pillar.max_score || 0)
  const score = Number(pillar.score || 0)
  if (!max) return 'warn'
  const ratio = score / max
  if (ratio >= 0.75) return 'pass'
  if (ratio >= 0.45) return 'warn'
  return 'fail'
}

function findingText(item) {
  if (typeof item === 'string') return item
  if (!item || typeof item !== 'object') return ''
  return item.reason || item.message || item.text || item.label || ''
}

export default function VettingBadge({
  vetting,
  compact = false,
  expandable = true,
  defaultExpanded,
}) {
  const initialOpen =
    typeof defaultExpanded === 'boolean' ? defaultExpanded : !compact && expandable
  const [open, setOpen] = useState(initialOpen)
  const panelId = useId()

  if (!vetting) return null

  const statusKey = STATUS_META[vetting.status] ? vetting.status : 'canh_bao'
  const meta = STATUS_META[statusKey]
  const StatusIcon = meta.Icon
  const score = Math.max(0, Math.min(100, Math.round(Number(vetting.score ?? 0))))
  const pillars = Array.isArray(vetting.pillars) ? vetting.pillars : []
  const hardFailReasons = Array.isArray(vetting.hard_fail_reasons)
    ? vetting.hard_fail_reasons.map(findingText).filter(Boolean)
    : []
  const isHardFail = Boolean(vetting.hard_fail) || hardFailReasons.length > 0

  const pillContent = (
    <>
      <StatusIcon size={compact ? 16 : 18} aria-hidden="true" />
      <span>{meta.prefix}</span>
      <span className="vb-pill-score">{score}/100</span>
      {expandable ? (
        open ? (
          <ChevronUp size={15} className="vb-pill-chevron" aria-hidden="true" />
        ) : (
          <ChevronDown size={15} className="vb-pill-chevron" aria-hidden="true" />
        )
      ) : null}
    </>
  )

  return (
    <div className={`vb-root${compact ? ' is-compact' : ''}`}>
      <div className="vb-head">
        {expandable ? (
          <button
            type="button"
            className={`vb-pill vb-pill-btn ${meta.tone}`}
            aria-expanded={open}
            aria-controls={panelId}
            aria-label={`${meta.prefix} ${score}/100 điểm — ${open ? 'Thu gọn' : 'Xem'} chi tiết 4 trụ cột kiểm duyệt`}
            onClick={() => setOpen((prev) => !prev)}
          >
            {pillContent}
          </button>
        ) : (
          <span className={`vb-pill ${meta.tone}`}>{pillContent}</span>
        )}
        {isHardFail ? (
          <span className="vb-hardfail-chip">
            <OctagonAlert size={14} aria-hidden="true" />
            Từ chối tự động
          </span>
        ) : null}
      </div>

      {expandable && open ? (
        <div
          id={panelId}
          className="vb-panel"
          role="region"
          aria-label="Chi tiết kiểm duyệt 4 trụ cột"
        >
          {isHardFail ? (
            <div className="vb-hardfail-box" role="alert">
              <OctagonAlert size={19} aria-hidden="true" />
              <div>
                <strong>Cảnh báo vi phạm nghiêm trọng — Từ chối tự động</strong>
                <ul className="vb-hardfail-list">
                  {hardFailReasons.length > 0 ? (
                    hardFailReasons.map((reason, idx) => <li key={idx}>{reason}</li>)
                  ) : (
                    <li>
                      Sản phẩm có dấu hiệu chứa chất cấm hoặc nội dung quảng cáo không đạt chuẩn an
                      toàn mỹ phẩm.
                    </li>
                  )}
                </ul>
              </div>
            </div>
          ) : null}

          {vetting.summary ? <p className="vb-summary">{vetting.summary}</p> : null}

          {pillars.length > 0 ? (
            <>
              <div className="vb-pillars-head">
                <span className="vb-pillars-title">Điểm chi tiết 4 trụ cột kiểm duyệt</span>
                <span className="vb-pillars-title tabular-nums">Tổng {score}/100 điểm</span>
              </div>
              <div className="vb-pillars">
                {pillars.map((pillar) => {
                  const tone = pillarStatus(pillar)
                  const maxScore = Math.max(1, Number(pillar.max_score ?? 20))
                  const pScore = Math.max(0, Math.min(maxScore, Number(pillar.score ?? 0)))
                  const pct = Math.round((pScore / maxScore) * 100)
                  const label = pillar.name || PILLAR_FALLBACK_NAMES[pillar.id] || pillar.id
                  const findings = Array.isArray(pillar.findings)
                    ? pillar.findings.map(findingText).filter(Boolean)
                    : []
                  return (
                    <div key={pillar.id || label} className="vb-pillar">
                      <div className="vb-pillar-top">
                        <span className="vb-pillar-name">{label}</span>
                        <span className={`vb-pillar-score is-${tone}`}>
                          {pScore}/{maxScore}
                        </span>
                      </div>
                      <div
                        className="vb-track"
                        role="progressbar"
                        aria-label={label}
                        aria-valuemin={0}
                        aria-valuemax={maxScore}
                        aria-valuenow={pScore}
                      >
                        <div className={`vb-fill is-${tone}`} style={{ width: `${pct}%` }} />
                      </div>
                      {findings.length > 0 ? (
                        <ul className="vb-findings">
                          {findings.map((line, idx) => (
                            <li key={idx}>{line}</li>
                          ))}
                        </ul>
                      ) : null}
                    </div>
                  )
                })}
              </div>
            </>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
