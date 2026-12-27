import React, { useState, useRef } from 'react'
import { Columns2, MoveHorizontal } from 'lucide-react'
import PhotoZoom from './PhotoZoom'

function clamp(n, min, max) {
  return Math.min(max, Math.max(min, n))
}

const BeforeAfterSlider = React.memo(function BeforeAfterSlider({
  baseSrc,
  baseLabel,
  baseCount,
  baseTime,
  newSrc,
  newLabel,
  newCount,
  newTime,
  viewKey,
}) {
  const [mode, setMode] = useState('slider')
  const [pos, setPos] = useState(50)
  const [dragging, setDragging] = useState(false)
  const [failedKey, setFailedKey] = useState('')
  const stageRef = useRef(null)

  const imgFailed = failedKey === viewKey

  function updateFromClientX(clientX) {
    const el = stageRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (!rect.width) return
    setPos(clamp(((clientX - rect.left) / rect.width) * 100, 2, 98))
  }

  function handlePointerDown(e) {
    if (e.button != null && e.button !== 0) return
    e.currentTarget.setPointerCapture?.(e.pointerId)
    setDragging(true)
    updateFromClientX(e.clientX)
  }

  function handlePointerMove(e) {
    if (!dragging) return
    updateFromClientX(e.clientX)
  }

  function handlePointerUp(e) {
    if (!dragging) return
    e.currentTarget.releasePointerCapture?.(e.pointerId)
    setDragging(false)
  }

  function handleKeyDown(e) {
    const step = e.shiftKey ? 15 : 5
    if (e.key === 'ArrowLeft') {
      e.preventDefault()
      setPos((p) => clamp(p - step, 0, 100))
    } else if (e.key === 'ArrowRight') {
      e.preventDefault()
      setPos((p) => clamp(p + step, 0, 100))
    } else if (e.key === 'Home') {
      e.preventDefault()
      setPos(0)
    } else if (e.key === 'End') {
      e.preventDefault()
      setPos(100)
    }
  }

  return (
    <div className="ba-wrap">
      <div className="ba-toolbar">
        <div className="ba-modes" role="group" aria-label="Chế độ xem hai ảnh">
          <button
            type="button"
            className="ba-mode-btn"
            aria-pressed={mode === 'slider'}
            onClick={() => setMode('slider')}
          >
            <MoveHorizontal size={16} aria-hidden="true" />
            Kéo rèm
          </button>
          <button
            type="button"
            className="ba-mode-btn"
            aria-pressed={mode === 'side'}
            onClick={() => setMode('side')}
          >
            <Columns2 size={16} aria-hidden="true" />
            Song song
          </button>
        </div>
      </div>

      {mode === 'slider' ? (
        <>
          {imgFailed ? (
            <p className="vh-note">
              Không tải được một trong hai ảnh. Chuyển sang chế độ Song song hoặc xem số liệu bên
              dưới.
            </p>
          ) : (
            <div
              ref={stageRef}
              className={`ba-stage${dragging ? ' is-dragging' : ''}`}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
            >
              <img
                key={'new-' + viewKey}
                src={newSrc}
                alt={newLabel}
                className="ba-img ba-img-after"
                draggable={false}
                onError={() => setFailedKey(viewKey)}
              />
              <div className="ba-before-layer" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>
                <img
                  key={'base-' + viewKey}
                  src={baseSrc}
                  alt={baseLabel}
                  className="ba-img ba-img-before"
                  draggable={false}
                  onError={() => setFailedKey(viewKey)}
                />
              </div>
              <span className="ba-tag ba-tag-left">{baseLabel}</span>
              <span className="ba-tag ba-tag-right">{newLabel}</span>
              <div
                className="ba-divider"
                style={{ left: `${pos}%` }}
                role="slider"
                tabIndex={0}
                aria-label={`So sánh ${baseLabel} và ${newLabel}`}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(pos)}
                aria-valuetext={`${Math.round(pos)}% ảnh ${baseLabel}`}
                onKeyDown={handleKeyDown}
              >
                <span className="ba-handle" aria-hidden="true">
                  <MoveHorizontal size={16} />
                </span>
              </div>
            </div>
          )}

          <div className="ba-captions">
            <div className="ba-caption-item">
              <div className="ba-thumb-zoom">
                <PhotoZoom key={'zoom-base-' + viewKey} src={baseSrc} label={baseLabel} />
              </div>
              <div className="ba-caption-text">
                <b className="tabular-nums">
                  {baseLabel} · {baseCount} tổn thương
                </b>
                <small className="tabular-nums">{baseTime}</small>
              </div>
            </div>
            <div className="ba-caption-item">
              <div className="ba-thumb-zoom">
                <PhotoZoom key={'zoom-new-' + viewKey} src={newSrc} label={newLabel} />
              </div>
              <div className="ba-caption-text">
                <b className="tabular-nums">
                  {newLabel} · {newCount} tổn thương
                </b>
                <small className="tabular-nums">{newTime}</small>
              </div>
            </div>
          </div>
        </>
      ) : (
        <div className="vh-photos">
          <figure>
            <PhotoZoom key={'side-base-' + viewKey} src={baseSrc} label={baseLabel} />
            <figcaption>
              <b className="tabular-nums">
                {baseLabel} · {baseCount} tổn thương
              </b>
              <small className="tabular-nums">{baseTime}</small>
            </figcaption>
          </figure>
          <figure>
            <PhotoZoom key={'side-new-' + viewKey} src={newSrc} label={newLabel} />
            <figcaption>
              <b className="tabular-nums">
                {newLabel} · {newCount} tổn thương
              </b>
              <small className="tabular-nums">{newTime}</small>
            </figcaption>
          </figure>
        </div>
      )}
    </div>
  )
})

export default BeforeAfterSlider
