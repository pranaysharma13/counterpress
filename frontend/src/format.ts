// Display helpers. The backend already rounds money to cents; these only format.

export function money(n: number): string {
  const sign = n < 0 ? '−' : ''
  return `${sign}$${Math.abs(n).toFixed(2)}`
}

export function signedMoney(n: number): string {
  return n > 0 ? `+${money(n)}` : money(n)
}

export function percent(p: number, digits = 2): string {
  return `${(p * 100).toFixed(digits)}%`
}

/** A probability with one decimal, without ever rounding "unlikely" to 0% or "likely" to 100%. */
export function chance(p: number): string {
  if (p > 0 && p < 0.001) return '<0.1%'
  if (p < 1 && p > 0.999) return '>99.9%'
  return percent(p, 1)
}
