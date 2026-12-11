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
