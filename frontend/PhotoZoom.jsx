import React, { useRef, useState } from 'react'
import { Maximize2, X } from 'lucide-react'

export default function PhotoZoom({ src, label, children }) {
  const dialog = useRef(null)
  const [opened, setOpened] = useState(false)
  const [failed, setFailed] = useState(false)
  const image = (
    <>
      <img src={src} alt={label} onError={() => setFailed(true)} />
      {children}
    </>
  )
  if (failed)
    return <p className="notice">Không tải được ảnh. Bạn vẫn có thể xem các số liệu đã lưu.</p>
  return (
    <>
      <button
        type="button"
        className="zoom-photo"
        aria-label={'Phóng to ảnh ' + label}
        onClick={() => {
          setOpened(true)
          dialog.current.showModal()
        }}
      >
        {image}
        <span>
          <Maximize2 size={17} />
        </span>
      </button>
      <dialog
        ref={dialog}
        className="photo-dialog"
        aria-label={label}
        onClose={() => setOpened(false)}
      >
        <button className="close" onClick={() => dialog.current.close()} aria-label="Đóng ảnh">
          <X />
        </button>
        {opened && <div className="photo-full">{image}</div>}
      </dialog>
    </>
  )
}
