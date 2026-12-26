import React, { useEffect, useState, useRef } from 'react'
import {
  Undo2,
  Send,
  MapPin,
  ArrowRight,
  Camera,
  Check,
  MessageCircle,
  ChevronRight,
} from 'lucide-react'
import ScanPhoto from './ScanPhoto'
import { total } from './views'
const levels = { nhe: 'Nhẹ', trung_binh: 'Trung bình', nang: 'Nặng', rat_nang: 'Rất nặng' }
const types = {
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
const regions = { tran: 'Trán', ma_trai: 'Má trái', ma_phai: 'Má phải', mui: 'Mũi', cam: 'Cằm' }
const post = (data) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(data),
})
function Bubble({ text, role, citations }) {
  return (
    <div className={'bubble ' + role}>
      {text}
      {citations?.map((c) => (
        <a key={c.n} target="_blank" rel="noreferrer" href={c.url}>
          [{c.n}] {c.source}
        </a>
      ))}
    </div>
  )
}
function Probabilities({ items }) {
  return items.map(({ id, name, prob }) => (
    <div className="probability" key={id}>
      <span>{name}</span>
      <b>{Math.round(prob * 100)}%</b>
      <progress aria-label={name} value={prob} max={1} />
    </div>
  ))
}
export const Summary = React.memo(function Summary({ visit, navigate }) {
  const v = visit.vision
  const predictions = Object.entries(v.acne_type_probs ?? {})
    .filter(([, p]) => p >= 0.05)
    .sort((a, b) => b[1] - a[1])
    .map(([id, prob]) => ({ id, name: types[id] || id, prob }))
  return (
    <aside className="summary panel">
      <ScanPhoto visit={visit} />
      {total(v) > 0 && v.severity && (
        <div className="tally">
          <b>Mức độ ước tính</b>
          <b>{levels[v.severity]}</b>
        </div>
      )}
      {total(v) > 0 && v.severity_set?.length > 1 && (
        <small>Các mức có thể gặp · {v.severity_set.map((k) => levels[k]).join(', ')}</small>
      )}
      {total(v) > 0 && predictions.length > 0 && (
        <details>
          <summary>Khả năng theo ảnh (từ 5%)</summary>
          <Probabilities items={predictions} />
        </details>
      )}
      <details hidden={v.face_detected === false}>
        <summary>Chi tiết theo vùng mặt</summary>
        {Object.entries(v.counts_by_region ?? {}).map(([key, n]) => (
          <div key={key} className="tally">
            {regions[key] || key}
            <b>{n}</b>
          </div>
        ))}
      </details>
      {!!visit.notes?.length && (
        <details>
          <summary>Thông tin đã xác nhận</summary>
          {visit.notes.map((n) => (
            <div key={n.id} className="tally">
              <span>{n.label}</span>
              <b>{n.value_label}</b>
            </div>
          ))}
        </details>
      )}
      <small>Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ.</small>
      <button onClick={() => navigate('history')} className="secondary">
        Xem theo dõi <ArrowRight />
      </button>
    </aside>
  )
})
export function canType(out, reader) {
  return !out.multi_select && !out.red_flag && (out.done || reader === 'that')
}

export default function Chat({ api, id, navigate, reader }) {
  const [visit, setVisit] = useState(),
    [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  const [choices, setChoices] = useState([]),
    [text, setText] = useState(''),
    [parsed, setParsed] = useState(null)
  const latest = useRef()
  const out = visit?.output
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    async function load() {
      const key = id || (await api('/api/scans', { signal })).at(-1)?.id
      const v = key ? await api('/api/scans/' + encodeURIComponent(key), { signal }) : null
      if (!signal.aborted) {
        setVisit(v)
        setChoices(v?.output?.checked ?? [])
      }
    }
    load().catch((e) => {
      if (!signal.aborted) setError(e.message)
    })
    return () => {
      controller.abort()
    }
  }, [api, id])
  useEffect(() => {
    if (visit?.revision) latest.current?.scrollIntoView({ block: 'nearest' })
  }, [visit])
  async function answer(data) {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      const v = await api(
        '/api/scans/' + visit.id + '/chat',
        post({ ...data, revision: visit.revision }),
      )
      setVisit(v)
      setChoices(v.output.checked ?? [])
      setParsed(null)
      setText('')
    } catch (e) {
      setError(
        e.status === 409
          ? 'Hội thoại đã thay đổi hoặc kết thúc. Hãy tải lại trang để xem lượt mới nhất.'
          : e.message,
      )
    } finally {
      setBusy(false)
    }
  }
  async function submit(e) {
    e.preventDefault()
    if (!text.trim() || busy) return
    if (out.done) return answer({ question: text.trim() })
    setBusy(true)
    setError('')
    try {
      const data = await api(
        '/dialogue/read',
        post({ message: text, question_id: out.question_id }),
      )
      if (
        !Object.keys(data.facts).length &&
        !data.screening.length &&
        !Object.keys(data.notes ?? {}).length
      )
        setError('Chưa nhận diện được câu trả lời. Hãy chọn một phương án ở trên.')
      else setParsed(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }
  if (!visit)
    return (
      <section className="panel empty">
        <MessageCircle size={38} />
        <h2>{error || (visit === null ? 'Bắt đầu từ ảnh khuôn mặt' : 'Đang tải hội thoại…')}</h2>
        {(error || visit === null) && (
          <>
            <p>Chụp hoặc tải ảnh lên để trò chuyện với trợ lý.</p>
            <button className="primary" onClick={() => navigate('capture')}>
              <Camera />
              Chụp ảnh
            </button>
          </>
        )}
      </section>
    )
  return (
    <section className="chat">
      <h1>{visit.done ? 'Kết quả tham khảo' : 'Trò chuyện cùng trợ lý'}</h1>
      {visit.demo && (
        <p className="notice">
          Bản demo · Số liệu và nhận định dựa trên dữ liệu mẫu, không phản ánh làn da của bạn.
        </p>
      )}
      <div className="chatGrid">
        <Summary {...{ visit, navigate }} />
        <section className="panel thread">
          <div className="bot">
            <img src="/mark.svg" width="29" alt="" />
            Trợ lý AcneTrack
          </div>
          <div className="messages">
            {visit.messages.map((m, i) => (
              <Bubble key={i} {...m} />
            ))}
          </div>
          <div ref={latest}>
            <div aria-live="polite" aria-atomic="true">
              <Bubble
                text={out.answer || out.next_question}
                role={out.red_flag ? 'warning' : 'assistant'}
                citations={out.citations}
              />
            </div>
            {out.done && !out.red_flag && !!out.possibilities?.length && (
              <details>
                <summary>Mức phù hợp sau hội thoại</summary>
                <Probabilities items={out.possibilities} />
              </details>
            )}
            {out.done ? (
              !['tu_hai', 'sjs_ten', 'mat_do_dau'].includes(out.red_flag) && (
                <a
                  href="https://www.google.com/maps/search/phòng+khám+da+liễu/"
                  target="_blank"
                  rel="noreferrer"
                  className="clinic"
                >
                  <MapPin size={18} />
                  Tìm phòng khám da liễu
                  <ChevronRight size={16} />
                </a>
              )
            ) : (
              <div className="options">
                {out.question_id === 'sang_loc' && !!out.checked?.length && (
                  <p className="notice">
                    Ảnh có thể có nốt lớn nên trợ lý đã đánh dấu sẵn. Bạn có thể bỏ chọn trước khi
                    xác nhận.
                  </p>
                )}
                {out.options.map((o) =>
                  out.multi_select ? (
                    <label key={o.id}>
                      <input
                        type="checkbox"
                        disabled={busy}
                        checked={choices.includes(o.id)}
                        onChange={(e) =>
                          setChoices(
                            e.target.checked
                              ? [...choices, o.id]
                              : choices.filter((k) => k !== o.id),
                          )
                        }
                      />
                      {o.label}
                    </label>
                  ) : (
                    <button
                      key={o.id}
                      className="secondary"
                      disabled={busy || !!parsed}
                      onClick={() => answer({ choices: [o.id] })}
                    >
                      {o.label}
                    </button>
                  ),
                )}
                {out.multi_select && (
                  <button className="primary" disabled={busy} onClick={() => answer({ choices })}>
                    {choices.length ? 'Xác nhận lựa chọn' : 'Không có dấu hiệu nào'}
                    <ArrowRight />
                  </button>
                )}
              </div>
            )}
            {visit.can_undo && !parsed && (
              <button
                className="undo"
                type="button"
                disabled={busy}
                onClick={() => answer({ undo: true })}
              >
                <Undo2 size={17} /> Quay lại câu trước
              </button>
            )}
            {parsed && (
              <div className="confirm">
                <b>Thông tin này có đúng không?</b>
                {parsed.understood.map((o) => (
                  <p key={o.id}>
                    {o.label} — {o.value_label}
                  </p>
                ))}
                <button
                  className="primary"
                  disabled={busy}
                  onClick={() =>
                    answer({
                      facts: parsed.facts,
                      reported: parsed.screening,
                      notes: parsed.notes ?? {},
                      message: text,
                    })
                  }
                >
                  <Check />
                  Xác nhận
                </button>{' '}
                <button className="secondary" onClick={() => setParsed(null)}>
                  Sửa
                </button>
              </div>
            )}
            {error && (
              <p className="error" role="alert">
                {error}
              </p>
            )}
            {busy && <p role="status">Đang xử lý…</p>}
            {reader === 'tat' && !out.done && !out.multi_select && (
              <small>
                Hãy chọn một câu trả lời ở trên. Bạn có thể gõ câu hỏi sau khi có kết quả.
              </small>
            )}
            {!parsed && canType(out, reader) && (
              <form onSubmit={submit} className="composer">
                <input
                  aria-label="Tin nhắn"
                  value={text}
                  maxLength={out.done ? 500 : 1000}
                  placeholder={out.done ? 'Hỏi thêm về chăm sóc da…' : 'Hoặc nhập câu trả lời…'}
                  onChange={(e) => setText(e.target.value)}
                  disabled={busy}
                />
                <button aria-label="Gửi" className="primary" disabled={busy || !text.trim()}>
                  <Send size={18} />
                </button>
              </form>
            )}
          </div>
        </section>
      </div>
    </section>
  )
}
