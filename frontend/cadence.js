// Quy tắc gợi ý chu kỳ chụp & bước tiếp theo minh bạch ở Web (0 AI/model mới).
// Cơ sở y văn: AAD 2024 Guidelines of Care for Acne Vulgaris, NICE NG198,
// và hướng dẫn chụp ảnh da liễu từ xa (Store-and-Forward Acne Teledermatology).

const DAY_MS = 24 * 60 * 60 * 1000

const SEVERE_OR_MODERATE = new Set(['trung_binh', 'nang', 'rat_nang'])

function activeCount(vision) {
  return Object.values(vision?.counts_by_type ?? {}).reduce((sum, n) => sum + (Number(n) || 0), 0)
}

function toDayStart(value) {
  if (!value) return null
  const str = String(value)
  const dateOnly = /^(\d{4})-(\d{2})-(\d{2})$/.exec(str)
  if (dateOnly) {
    return Date.UTC(Number(dateOnly[1]), Number(dateOnly[2]) - 1, Number(dateOnly[3]))
  }
  const d = new Date(str)
  if (Number.isNaN(d.getTime())) return null
  return Date.UTC(d.getFullYear(), d.getMonth(), d.getDate())
}

export function daysBetweenDates(older, newer) {
  const a = toDayStart(older)
  const b = toDayStart(newer)
  if (a == null || b == null) return null
  return Math.round((b - a) / DAY_MS)
}

export function treatmentWeeks(visit) {
  if (!visit?.on_treatment || !visit?.treatment_start_date) return null
  const refDate = visit.created_at || visit.created || new Date().toISOString()
  const elapsed = daysBetweenDates(visit.treatment_start_date, refDate)
  if (elapsed == null) return null
  return Math.max(0, Math.floor(elapsed / 7))
}

export function recommendCadence({ visit, comparison } = {}) {
  const severity = visit?.vision?.severity || null
  const count = activeCount(visit?.vision)
  const onTreatment = Boolean(visit?.on_treatment)
  const weeks = treatmentWeeks(visit)
  const status = comparison?.inconclusive ? null : comparison?.status || null

  let days = 28
  let rationale =
    'Với tình trạng nhẹ, ổn định hoặc đang cải thiện đều, chụp mỗi 4 tuần giúp hạn chế nhiễu ánh sáng và dao động sinh lý ngắn ngày.'

  if (status === 'xau_di') {
    days = 14
    rationale =
      'Tổn thương đang có xu hướng tăng; theo dõi mỗi 2 tuần giúp ghi nhận diễn tiến rõ ràng và kịp chuẩn bị dữ liệu nếu cần đi khám.'
  } else if (status === 'khong_dap_ung') {
    days = 14
    rationale =
      'Chưa ghi nhận cải thiện rõ sau thời gian theo dõi; giữ mốc 2 tuần để đối chiếu sát và trao đổi cùng bác sĩ da liễu.'
  } else if (onTreatment && (weeks == null || weeks < 8)) {
    days = 14
    rationale =
      'Giai đoạn đầu điều trị (dưới 8 tuần) nên chụp 2 tuần/lần để theo dõi tiến triển sớm; đáp ứng rõ thường cần từ 6–8 tuần.'
  } else if (count > 0 && SEVERE_OR_MODERATE.has(severity)) {
    days = 14
    rationale =
      'Mức độ ước tính từ Trung bình trở lên nên chụp mỗi 2 tuần để theo dõi sát biến động theo từng vùng mặt.'
  }

  let milestoneLabel =
    'Gợi ý theo dõi: 14 ngày khi theo dõi sát hoặc mới điều trị, 28 ngày khi duy trì; tránh so sánh dưới 3 ngày.'
  let milestonePhase = 'maintenance'

  if (onTreatment && weeks != null) {
    milestoneLabel = `Tuần ${weeks} / 12 tuần — mốc sớm 6–8 tuần, đánh giá đầy đủ ở 12 tuần`
    if (weeks < 6) milestonePhase = 'early'
    else if (weeks < 12) milestonePhase = 'midpoint'
    else milestonePhase = 'full'
  } else if (onTreatment) {
    milestoneLabel =
      'Đang điều trị — bổ sung ngày bắt đầu để theo dõi mốc sớm 6–8 tuần và đầy đủ 12 tuần'
    milestonePhase = 'early'
  }

  return {
    days,
    title: `Gợi ý chụp lại sau ${days} ngày`,
    rationale,
    milestoneLabel,
    milestonePhase,
    treatmentWeek: weeks,
    citation: 'Tham khảo: AAD 2024, NICE NG198 & hướng dẫn chụp ảnh da liễu từ xa',
  }
}

export function nextStepGuidance({ visit, comparison, daysBetween } = {}) {
  const onTreatment = Boolean(visit?.on_treatment)
  const weeks = treatmentWeeks(visit)

  if (!comparison) {
    return {
      headline: 'Đã lưu ảnh mốc để bắt đầu theo dõi',
      action:
        'Chụp lần tiếp theo sau 14–28 ngày ở cùng ánh sáng tự nhiên và góc mặt để so sánh thay đổi theo từng vùng da.',
      tone: 'neutral',
      prompts: [
        'Chăm sóc da mụn hằng ngày nên giữ những bước cơ bản nào?',
        'Làm sao chụp ảnh theo dõi da ít bị lệch ánh sáng nhất?',
      ],
    }
  }

  if (comparison.status == null && !comparison.inconclusive) {
    return {
      headline: 'Chưa đủ điều kiện so sánh hai lần chụp này',
      action:
        'Hai ảnh có khác biệt về góc mặt, khoảng cách hoặc độ nét. Ở lần chụp tới, hãy giữ cùng góc mặt và ánh sáng đều để hệ thống đối chiếu chính xác hơn.',
      tone: 'caution',
      prompts: [
        'Những yếu tố nào dễ làm sai lệch kết quả theo dõi da?',
        'Chăm sóc da mụn dịu nhẹ hằng ngày cần lưu ý gì?',
      ],
    }
  }

  if (comparison.inconclusive || (daysBetween != null && daysBetween < 3)) {
    return {
      headline: 'Khoảng cách hai ảnh còn quá ngắn để kết luận',
      action:
        'Trong dưới 3 ngày, khác biệt ánh sáng và dao động sinh lý thường lớn hơn thay đổi thật của da. Hãy đợi ít nhất 14 ngày trước lần so sánh tiếp theo.',
      tone: 'neutral',
      prompts: [
        'Vì sao cần đợi nhiều tuần mới đánh giá được sự thay đổi của da?',
        'Thói quen sinh hoạt nào hỗ trợ da mụn ổn định hơn?',
      ],
    }
  }

  if (comparison.status === 'cai_thien') {
    return {
      headline: 'Làn da đang có tín hiệu cải thiện',
      action:
        onTreatment && weeks != null && weeks < 12
          ? 'Tiếp tục duy trì đều đặn quy trình hiện tại và chụp lại theo lịch; đánh giá đáp ứng đầy đủ thường cần 12 tuần.'
          : 'Duy trì thói quen chăm sóc dịu nhẹ hiện tại và chụp lại sau 28 ngày để theo dõi độ ổn định lâu dài.',
      tone: 'positive',
      prompts: [
        'Khi mụn đang giảm dần thì nên duy trì chăm sóc da thế nào?',
        'Cách bảo vệ da để hạn chế vết thâm sau khi mụn xẹp?',
      ],
    }
  }

  if (comparison.status === 'xau_di') {
    return {
      headline: 'Tổn thương có xu hướng tăng so với mốc trước',
      action:
        'Tránh tự nặn mụn hoặc thử nhiều sản phẩm mới cùng lúc. Nếu xuất hiện sưng đau nhiều, mụn lan rộng hoặc kéo dài, hãy sớm đi khám bác sĩ da liễu.',
      tone: 'alert',
      prompts: [
        'Da đang xấu đi cần lưu ý gì khi chăm sóc hằng ngày?',
        'Những dấu hiệu nào cho thấy nên đi khám bác sĩ da liễu sớm?',
        'Thói quen nào dễ khiến mụn viêm bùng phát nặng hơn?',
      ],
    }
  }

  if (comparison.status === 'khong_dap_ung') {
    return {
      headline: 'Da chưa cải thiện rõ sau thời gian theo dõi',
      action:
        'Nếu đã kiên trì 8–12 tuần mà tình trạng ít chuyển biến, bạn nên in Báo cáo tổng hợp để trao đổi trực tiếp với bác sĩ da liễu.',
      tone: 'caution',
      prompts: [
        'Bao lâu điều trị chưa đỡ thì nên đi khám lại bác sĩ?',
        'Cần chuẩn bị thông tin gì trước buổi khám da liễu?',
        'Những thói quen nào có thể làm chậm tiến triển của làn da?',
      ],
    }
  }

  return {
    headline: 'Tình trạng da tương đối ổn định',
    action:
      onTreatment && weeks != null && weeks < 8
        ? 'Trong 6–8 tuần đầu điều trị, mức độ ổn định là điều thường gặp. Hãy duy trì đều đặn và chụp lại sau 14 ngày để đánh giá tiếp.'
        : 'Giữ quy trình làm sạch và dưỡng ẩm dịu nhẹ, chụp lại sau 14–28 ngày để theo dõi xu hướng dài hạn.',
    tone: 'neutral',
    prompts: [
      'Chăm sóc da mụn vùng hay nổi thế nào cho dịu nhẹ?',
      'Khi nào nên đi khám bác sĩ da liễu để được tư vấn thêm?',
    ],
  }
}
