// Reuse the previous UI's reminder preference. Photos and chat never go into localStorage.
export function readLocal(key) {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

export function writeLocal(key, value) {
  try {
    if (value == null) localStorage.removeItem(key)
    else localStorage.setItem(key, value)
    return true
  } catch {
    return false
  }
}

export function nextReminder(created) {
  const date = new Date(created)
  const days = Number(readLocal('remindDays'))
  date.setDate(date.getDate() + ([7, 14, 30].includes(days) ? days : 14))
  return date
}
