import React, { useEffect, useState } from 'react'
import { ArrowRight, CircleCheck, CircleX, LoaderCircle, RotateCcw } from 'lucide-react'
import './context.css'

// Câu phụ (vd. "khi ngừng kem đó…") chỉ hiện khi câu gốc được trả lời đúng giá trị cần.
export const shown = (q, context) =>
  Object.entries(q.requires ?? {}).every(([k, v]) => context[k] === v)

// Bỏ câu phụ không còn đủ điều kiện sau khi đổi câu gốc.
export function toggle(groups, context, qid, value) {
  const next = { ...context }
  if (next[qid] === value) delete next[qid]
  else next[qid] = value
  for (const g of groups)
    for (const q of g.questions) if (q.id in next && !shown(q, next)) delete next[q.id]
  return next
}

const EXAMPLES = {
  tinh_trang: 'Ví dụ: mụn mọc ở cằm hơn 3 tháng, có mủ, ấn vào thấy đau…',
  thoi_quen: 'Ví dụ: hay thức khuya, đeo khẩu trang cả ngày, trang điểm thường xuyên…',
  san_pham: 'Ví dụ: đang bôi adapalene buổi tối, dùng sữa rửa mặt có BHA…',
}

// Ba lớp câu hỏi (tình trạng mụn, thói quen, sản phẩm), mỗi lớp một trang, hỏi trong lúc máy chủ
// phân tích ảnh. Không bắt buộc. Lời tự mô tả được chuyển sang trang trò chuyện để bộ đọc hiểu
// và người dùng xác nhận trước khi dùng.
export default function ContextLayers({ api, navigate, visit, failed, photos, reader, onBack }) {
  const [groups, setGroups] = useState([])
  const [context, setContext] = useState({})
  const [notes, setNotes] = useState({})
  const [layer, setLayer] = useState(0)
  const [finishing, setFinishing] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    api('/api/context', { signal: controller.signal })
      .then(setGroups)
      .catch(() => {})
    return () => controller.abort()
  }, [api])
  async function finish() {
    if (!visit || finishing) return
    setFinishing(true)
    const draft = Object.values(notes)
      .map((t) => t.trim())
      .filter(Boolean)
      .join('. ')
    if (draft) sessionStorage.setItem('draft:' + visit.id, draft.slice(0, 1000))
    if (Object.keys(context).length) {
      // Thông tin thêm là không bắt buộc: lỗi gửi không chặn người dùng xem kết quả.
      await api('/api/scans/' + visit.id + '/context', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision: visit.revision, context }),
      }).catch(() => {})
    }
    navigate('chat/' + visit.id)
  }
  const g = groups[layer]
  const last = layer >= groups.length - 1
  const answered = g?.questions.some((q) => context[q.id]) || !!notes[g?.id]?.trim()
  const what = photos > 1 ? `${photos} ảnh` : 'ảnh'
  return (
    <section className="capture analysing">
      <div className="intro">
        <h1>Đang phân tích ảnh</h1>
        <p>
          Trong lúc chờ, bạn trả lời vài câu để nhận định sát với bạn hơn. Không bắt buộc, có thể bỏ
          qua.
        </p>
      </div>
      <p role="status" className={'analysis-status ' + (visit ? 'ok' : failed ? 'bad' : '')}>
        {visit ? <CircleCheck /> : failed ? <CircleX /> : <LoaderCircle />}
        {visit ? `Đã phân tích xong ${what}` : failed || `Đang phân tích ${what}…`}
      </p>
      {failed && (
        <button className="secondary back" onClick={onBack}>
          <RotateCcw /> Quay lại chụp ảnh
        </button>
      )}
      {g ? (
        <div className="layer panel">
          <ol className="layer-steps" aria-label="Các nhóm câu hỏi">
            {groups.map((x, i) => (
              <li
                key={x.id}
                className={i === layer ? 'active' : i < layer ? 'done' : ''}
                aria-current={i === layer ? 'step' : undefined}
              >
                {x.name}
              </li>
            ))}
          </ol>
          <h2>
            {layer + 1}/{groups.length} · {g.name}
          </h2>
          <p className="hint">Bấm lại một lựa chọn để bỏ chọn.</p>
          {g.questions
            .filter((q) => shown(q, context))
            .map((q) => (
              <div className="context-q" key={q.id} role="group" aria-label={q.text}>
                <span>{q.text}</span>
                <div>
                  {q.options.map((o) => (
                    <button
                      key={o.id}
                      type="button"
                      aria-pressed={context[q.id] === o.id}
                      onClick={() => setContext((old) => toggle(groups, old, q.id, o.id))}
                    >
                      {o.label}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          {reader === 'that' && (
            <label className="layer-note">
              Hoặc tự mô tả bằng lời của bạn
              <textarea
                rows={2}
                maxLength={300}
                value={notes[g.id] ?? ''}
                placeholder={EXAMPLES[g.id] || 'Kể thêm về tình trạng của bạn…'}
                onChange={(e) => setNotes((old) => ({ ...old, [g.id]: e.target.value }))}
              />
              <small>Trợ lý sẽ đọc và hỏi lại bạn trước khi dùng.</small>
            </label>
          )}
          <div className="layer-actions">
            {layer > 0 && (
              <button className="secondary" onClick={() => setLayer(layer - 1)}>
                Quay lại
              </button>
            )}
            {!last ? (
              <button className="primary" onClick={() => setLayer(layer + 1)}>
                {answered ? 'Tiếp' : 'Bỏ qua'} <ArrowRight />
              </button>
            ) : (
              <button className="primary" disabled={!visit || finishing} onClick={finish}>
                {visit ? 'Xem kết quả' : failed ? 'Chưa có kết quả' : 'Đang chờ phân tích…'}{' '}
                <ArrowRight />
              </button>
            )}
          </div>
        </div>
      ) : (
        visit && (
          <button className="primary" onClick={finish}>
            Xem kết quả <ArrowRight />
          </button>
        )
      )}
    </section>
  )
}
