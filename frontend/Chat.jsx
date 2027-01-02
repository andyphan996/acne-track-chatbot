import React, { useCallback, useEffect, useState, useRef } from 'react'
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
import ResultDashboard from './ResultDashboard'
import CareRecommendations from './CareRecommendations'

const post = (data) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(data),
})

function sameNotes(a, b) {
  if (a === b) return true
  if (!a?.length && !b?.length) return true
  if (a?.length !== b?.length) return false
  for (let i = 0; i < a.length; i++) {
    if (a[i].id !== b[i].id || a[i].value_label !== b[i].value_label) return false
  }
  return true
}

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

// Dòng chữ có vệt sáng quét qua trong lúc chờ (.thinking trong app.css).
function Thinking({ children }) {
  return (
    <p className="thinking" role="status">
      <span>{children}</span>
    </p>
  )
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

export const Summary = React.memo(function Summary({ visit, navigate, onJumpToChat }) {
  return (
    <ResultDashboard
      visitId={visit.id}
      vision={visit.vision}
      createdAt={visit.created_at}
      width={visit.width}
      height={visit.height}
      notes={visit.notes}
      context={visit.context}
      navigate={navigate}
      demo={visit.demo}
      done={visit.done}
      onJumpToChat={onJumpToChat}
    />
  )
})

// Câu hỏi gợi ý sau khi có nhận định. Bỏ các câu người dùng đã hỏi.
export function Suggestions({ items, asked = [], disabled, onPick }) {
  const said = new Set(asked.filter((m) => m.role === 'user').map((m) => m.text))
  const left = (items ?? []).filter((q) => !said.has(q))
  if (!left.length) return null
  return (
    <div className="suggestions" role="group" aria-label="Câu hỏi gợi ý">
      {left.map((q) => (
        <button
          key={q}
          type="button"
          className="secondary"
          disabled={disabled}
          onClick={() => onPick(q)}
        >
          {q}
        </button>
      ))}
    </div>
  )
}

// Màn quá thấp thì khung chat không cuộn riêng (app.css), phải cuộn cả trang.
const scrollsInside = (body) => getComputedStyle(body).overflowY === 'auto'

export function canType(out, reader) {
  return !out.multi_select && !out.red_flag && (out.done || reader === 'that')
}

export default function Chat({ api, id, navigate, reader, prefill = '', onPrefillConsumed }) {
  const [visit, setVisit] = useState(),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(''),
    [pending, setPending] = useState('') // câu hỏi vừa gửi, hiện ngay khi chưa có trả lời
  const [choices, setChoices] = useState([]),
    [text, setText] = useState(''),
    [parsed, setParsed] = useState(null)
  const bodyRef = useRef(null)
  const threadRef = useRef(null)
  // Lời tự mô tả từ màn phân tích ảnh (ContextLayers): đọc một lần, người dùng xác nhận hoặc sửa.
  const [draft, setDraft] = useState(() => (id && sessionStorage.getItem('draft:' + id)) || '')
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
    if (!visit?.revision) return
    threadRef.current?.scrollIntoView({ block: 'nearest' })
    // Đưa câu vừa hỏi lên đầu khung để đọc câu trả lời từ đầu; trả lời ngắn thì dừng ở cuối khung.
    const body = bodyRef.current
    const asked = [...(body?.querySelectorAll('.bubble.user') ?? [])].at(-1)
    if (!asked) return
    if (!scrollsInside(body)) asked.scrollIntoView({ block: 'start' })
    else body.scrollTop += asked.getBoundingClientRect().top - body.getBoundingClientRect().top
  }, [visit?.revision])

  useEffect(() => {
    const body = bodyRef.current
    if (!body || (!pending && !parsed)) return
    if (!scrollsInside(body)) body.scrollIntoView({ block: 'end' })
    else body.scrollTop = body.scrollHeight
  }, [pending, parsed])

  useEffect(() => {
    if (!prefill || !visit?.output) return
    if (visit.output.done && !visit.output.red_flag) {
      setText(prefill)
      onPrefillConsumed?.()
      threadRef.current?.scrollIntoView({ block: 'nearest' })
    }
  }, [prefill, visit?.id, visit?.output?.done, visit?.output?.red_flag, onPrefillConsumed])

  const jumpToChat = useCallback(() => {
    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches
    threadRef.current?.scrollIntoView({
      behavior: reducedMotion ? 'auto' : 'smooth',
      block: 'start',
    })
  }, [])

  async function answer(data) {
    if (busy) return
    setBusy(true)
    setError('')
    if (data.question) {
      setPending(data.question)
      setText('')
    }
    try {
      const v = await api(
        '/api/scans/' + visit.id + '/chat',
        post({ ...data, revision: visit.revision }),
      )
      setVisit((prev) => {
        if (prev && prev.id === v.id) {
          return {
            ...v,
            vision: prev.vision,
            notes: sameNotes(prev.notes, v.notes) ? prev.notes : v.notes,
          }
        }
        return v
      })
      setChoices(v.output.checked ?? [])
      setParsed(null)
      setText('')
    } catch (e) {
      setText(text) // gửi lỗi thì trả lại chữ đang gõ
      setError(
        e.status === 409
          ? 'Hội thoại đã thay đổi hoặc kết thúc. Hãy tải lại trang để xem lượt mới nhất.'
          : e.message,
      )
    } finally {
      setPending('')
      setBusy(false)
    }
  }

  async function read(message, questionId, quiet) {
    setBusy(true)
    setError('')
    try {
      const data = await api('/dialogue/read', post({ message, question_id: questionId }))
      if (
        !Object.keys(data.facts).length &&
        !data.screening.length &&
        !Object.keys(data.notes ?? {}).length
      ) {
        if (!quiet) setError('Chưa nhận diện được câu trả lời. Hãy chọn một phương án ở trên.')
      } else setParsed(data)
    } catch (e) {
      if (!quiet) setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (!draft || !visit || busy || parsed || visit.output.done || !canType(visit.output, reader))
      return
    sessionStorage.removeItem('draft:' + visit.id)
    setDraft('')
    setText(draft)
    read(draft, null, true)
  })

  function submit(e) {
    e.preventDefault()
    if (!text.trim() || busy) return
    if (out.done) return answer({ question: text.trim() })
    read(text, out.question_id)
  }

  if (!visit)
    return (
      <section className="panel empty">
        <MessageCircle size={38} aria-hidden="true" />
        <h1>
          {error
            ? 'Không tải được hội thoại'
            : visit === null
              ? 'Bắt đầu từ ảnh khuôn mặt'
              : 'Đang tải hội thoại…'}
        </h1>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {(error || visit === null) && (
          <>
            <p>Chụp hoặc tải ảnh lên để nhận tóm tắt làn da và trò chuyện với trợ lý.</p>
            <button type="button" className="primary" onClick={() => navigate('capture')}>
              <Camera aria-hidden="true" />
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
        <ResultDashboard
          visitId={visit.id}
          vision={visit.vision}
          createdAt={visit.created_at}
          width={visit.width}
          height={visit.height}
          notes={visit.notes}
          context={visit.context}
          navigate={navigate}
          demo={visit.demo}
          done={visit.done}
          onJumpToChat={jumpToChat}
        />
        <section ref={threadRef} id="chat-thread" className="panel thread">
          <div className="bot">
            <img src="/mark.svg" width="29" height="29" alt="" />
            Trợ lý AcneTrack
          </div>
          <div
            ref={bodyRef}
            className="thread-body"
            role="region"
            aria-label="Nội dung hội thoại"
            tabIndex={0}
          >
            {prefill && !out.done && !out.red_flag && (
              <p className="notice">
                Hoàn tất các câu hỏi triệu chứng bên dưới, sau đó câu hỏi “{prefill}” sẽ được điền
                sẵn để bạn bấm gửi.
              </p>
            )}
            <div className="messages">
              {visit.messages.map((m, i) => (
                <Bubble key={i} {...m} />
              ))}
            </div>
            <div aria-live="polite" aria-atomic="true">
              <Bubble
                text={out.answer || out.next_question}
                role={out.red_flag ? 'warning' : 'assistant'}
                citations={out.citations}
              />
            </div>
            {out.done && !pending && !out.red_flag && !!out.possibilities?.length && (
              <details>
                <summary>Cập nhật sau khi trả lời câu hỏi</summary>
                <Probabilities items={out.possibilities} />
              </details>
            )}
            {out.done ? (
              !pending &&
              !['tu_hai', 'sjs_ten', 'mat_do_dau'].includes(out.red_flag) && (
                <a
                  href="https://www.google.com/maps/search/phòng+khám+da+liễu/"
                  target="_blank"
                  rel="noreferrer"
                  className="clinic"
                >
                  <MapPin size={18} aria-hidden="true" />
                  Tìm phòng khám da liễu
                  <ChevronRight size={16} aria-hidden="true" />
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
                      type="button"
                      className="secondary"
                      disabled={busy || !!parsed}
                      onClick={() => answer({ choices: [o.id] })}
                    >
                      {o.label}
                    </button>
                  ),
                )}
                {out.multi_select && (
                  <button
                    type="button"
                    className="primary"
                    disabled={busy}
                    onClick={() => answer({ choices })}
                  >
                    {choices.length ? 'Xác nhận lựa chọn' : 'Không có dấu hiệu nào'}
                    <ArrowRight aria-hidden="true" />
                  </button>
                )}
              </div>
            )}
            {visit.can_undo && !parsed && !pending && (
              <button
                className="undo"
                type="button"
                disabled={busy}
                onClick={() => answer({ undo: true })}
              >
                <Undo2 size={17} aria-hidden="true" /> Quay lại câu trước
              </button>
            )}
            {parsed && (
              <div className="confirm">
                {text && <p className="hint">Bạn đã viết: “{text}”</p>}
                <b>Thông tin này có đúng không?</b>
                {parsed.understood.map((o) => (
                  <p key={o.id}>
                    {o.label} — {o.value_label}
                  </p>
                ))}
                <button
                  type="button"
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
                  <Check aria-hidden="true" />
                  Xác nhận
                </button>{' '}
                <button type="button" className="secondary" onClick={() => setParsed(null)}>
                  Sửa
                </button>
              </div>
            )}
            {pending && (
              <>
                <Bubble text={pending} role="user" />
                <Thinking>Đang suy nghĩ…</Thinking>
              </>
            )}
            {reader === 'tat' && !out.done && !out.multi_select && (
              <small>
                Hãy chọn một câu trả lời ở trên. Bạn có thể gõ câu hỏi sau khi có kết quả.
              </small>
            )}
          </div>
          <div className="thread-foot">
            {error && (
              <p className="error" role="alert">
                {error}
              </p>
            )}
            {busy && !pending && <Thinking>Đang xử lý…</Thinking>}
            {out.done && !out.red_flag && !parsed && !pending && (
              <Suggestions
                items={out.suggestions}
                asked={visit.messages}
                disabled={busy}
                onPick={(q) => answer({ question: q })}
              />
            )}
            {!parsed && canType(out, reader) && (
              <form onSubmit={submit} className="composer">
                <input
                  aria-label="Tin nhắn"
                  name="message"
                  autoComplete="off"
                  value={text}
                  maxLength={out.done ? 500 : 1000}
                  placeholder={out.done ? 'Hỏi thêm về chăm sóc da…' : 'Hoặc nhập câu trả lời…'}
                  onChange={(e) => setText(e.target.value)}
                  disabled={busy}
                />
                <button aria-label="Gửi" className="primary" disabled={busy || !text.trim()}>
                  <Send size={18} aria-hidden="true" />
                </button>
              </form>
            )}
          </div>
        </section>
      </div>
      <CareRecommendations
        api={api}
        scanId={visit.id}
        revision={`${visit.done ? 1 : 0}:${out.red_flag || ''}:${(visit.notes || [])
          .map((n) => `${n.id}=${n.value_label}`)
          .join('|')}:${visit.done ? 'done' : visit.revision}`}
        demo={visit.demo}
      />
    </section>
  )
}
