import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { Summary, canType } from './Chat'
import { Result } from './History'
import { fit, prepareImage } from './image'

describe('Chuẩn bị ảnh', () => {
  it.each([
    [4032, 3024, [2048, 1536]],
    [3000, 4000, [1536, 2048]],
    [500, 800, [500, 800]],
    [2048, 1024, [2048, 1024]],
  ])('giữ tỉ lệ ảnh %i × %i, không phóng ảnh nhỏ', (w, h, size) => {
    expect(fit(w, h)).toEqual(size)
  })
  it.each([
    { name: 'a.HEIC', type: '' },
    { name: 'b', type: 'image/heif' },
  ])('hướng dẫn đổi HEIC sang JPEG trước khi đọc ảnh', async (file) => {
    await expect(prepareImage(file)).rejects.toThrow(/iPhone.*JPEG/)
  })
  it('chặn tệp vượt giới hạn trước khi giải mã', async () => {
    await expect(
      prepareImage({ name: 'a.jpg', type: 'image/jpeg', size: 51 * 1024 ** 2 }),
    ).rejects.toThrow(/50 MB/)
  })
})

describe('Trò chuyện', () => {
  it('chỉ nhập câu trắc nghiệm khi bật bộ đọc, vẫn cho hỏi tiếp khi không có tổn thương', () => {
    expect(canType({ done: false }, 'tat')).toBe(false)
    expect(canType({ done: false }, 'that')).toBe(true)
    expect(canType({ done: false, multi_select: true }, 'that')).toBe(false)
    expect(canType({ done: true, probabilities: {} }, 'tat')).toBe(true)
    expect(canType({ done: true, red_flag: 'tu_hai' }, 'that')).toBe(false)
  })
  const visit = {
    created_at: '2026-01-01T10:00:00Z',
    id: 'mau',
    vision: {
      image_size: [640, 480],
      counts_by_region: { cam: 0 },
      counts_by_type: { papule: 0 },
      lesions: [],
      dark_spots: [{ type: 'dark_spot', box: [10, 20, 30, 40] }],
      severity: 'nhe',
      severity_set: ['nhe', 'nang'],
      acne_type_probs: { mun_trung_ca: 1 },
    },
    notes: [{ id: 'da', label: 'Loại da', value_label: 'Da dầu' }],
  }
  it('không phân độ ảnh chỉ có vết thâm kể cả khi dữ liệu cũ có nhãn', () => {
    const html = renderToStaticMarkup(<Summary visit={visit} />)
    expect(html).toContain('0 tổn thương')
    expect(html).toContain('Vết thâm')
    expect(html).toContain('Da dầu')
    expect(html).toContain('Phóng to ảnh đã lưu')
    expect(html).not.toMatch(/Mức độ ước tính|Các mức có thể gặp|Khả năng theo ảnh/)
  })
  it('hiển thị loại tổn thương, không tính vết thâm vào tổng', () => {
    const vision = {
      ...visit.vision,
      lesions: [{ type: 'papule', box: [20, 30, 40, 50] }],
      counts_by_type: { papule: 1 },
    }
    const html = renderToStaticMarkup(<Summary visit={{ ...visit, vision }} />)
    expect(html).toContain('1 tổn thương')
    expect(html).toContain('Sẩn viêm')
    expect(html).toContain('Mức độ ước tính')
    expect(html.match(/<rect/g)).toHaveLength(2)
  })
})

it('không kết luận diễn tiến từ hai ảnh cùng ngày', () => {
  const data = {
    status: 'xau_di',
    inconclusive: true,
    warnings: ['Cùng ngày'],
    reasons: [],
    by_region: {},
    new: 1,
    healed: 0,
    persisted: 1,
  }
  const html = renderToStaticMarkup(<Result data={data} />)
  expect(html).toContain('Cùng ngày')
  expect(html).toContain('Chưa đủ thời gian đánh giá')
  expect(html).not.toContain('Xấu đi')
})
