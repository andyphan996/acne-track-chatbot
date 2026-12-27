const LIMIT = 10 * 1024 ** 2
const SUPPORTED_MIME = new Set(['image/jpeg', 'image/png', 'image/webp'])
const EXT_TO_MIME = {
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
}
const HEIC =
  'Ảnh HEIC hoặc HEIF chưa được hỗ trợ. Trên iPhone, vào Cài đặt → Camera → Định dạng → Tương thích nhất để chụp ảnh JPEG, hoặc xuất ảnh hiện tại dưới dạng JPEG.'

export function fit(width, height) {
  const scale = Math.min(1, 2048 / Math.max(width, height))
  return [width, height].map((n) => Math.max(1, Math.round(n * scale)))
}

export function resolveImageMime(file) {
  const type = (file?.type || '').trim().toLowerCase()
  if (type) return SUPPORTED_MIME.has(type) ? type : ''
  const match = /\.(jpe?g|png|webp)$/i.exec(file?.name || '')
  return match ? EXT_TO_MIME[match[1].toLowerCase()] : ''
}

export async function prepareImage(file, signal, mirror = false) {
  if (/heic|heif/i.test(file.type || '') || /[.]hei[cf]$/i.test(file.name || '')) throw Error(HEIC)
  const mime = resolveImageMime(file)
  if (!mime) throw Error('Hãy chọn ảnh JPG, PNG hoặc WebP.')
  if (file.size > 50 * 1024 ** 2)
    throw Error('Hãy chọn ảnh nhỏ hơn 50 MB để trình duyệt có thể thu gọn ảnh.')
  const image = new Image()
  image.src = URL.createObjectURL(file)
  try {
    await image.decode().catch(() => {
      throw Error('Không đọc được ảnh. Hãy chọn ảnh tĩnh JPG, PNG hoặc WebP khác.')
    })
    signal?.throwIfAborted()
    const [width, height] = fit(image.naturalWidth, image.naturalHeight)
    if (
      !mirror &&
      width === image.naturalWidth &&
      height === image.naturalHeight &&
      file.size <= LIMIT
    ) {
      if (file.type) return file
      return new File([file], file.name || 'anh.jpg', { type: mime })
    }
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    if (!ctx) throw Error('Không thu gọn được ảnh. Hãy chọn ảnh có kích thước nhỏ hơn.')
    ctx.fillStyle = '#fff'
    ctx.fillRect(0, 0, width, height)
    if (mirror) {
      ctx.translate(width, 0)
      ctx.scale(-1, 1)
    }
    ctx.drawImage(image, 0, 0, width, height)
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.95))
    if (!blob || blob.size > LIMIT)
      throw Error('Không thể thu gọn ảnh xuống 10 MB. Hãy chọn ảnh nhỏ hơn.')
    signal?.throwIfAborted()
    return new File([blob], 'anh.jpg', { type: blob.type })
  } finally {
    URL.revokeObjectURL(image.src)
  }
}
