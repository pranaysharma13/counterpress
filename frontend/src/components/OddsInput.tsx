import { useId } from 'react'
import type { OddsFormat, OddsInputValue } from '../api'

const PLACEHOLDERS: Record<OddsFormat, string> = {
  american: '-110 or +250',
  decimal: '1.91',
  fractional: '10/11',
}

interface Props {
  label: string
  value: OddsInputValue
  onChange: (value: OddsInputValue) => void
}

export default function OddsInput({ label, value, onChange }: Props) {
  const id = useId()
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className="odds-input">
        <input
          id={id}
          value={value.value}
          inputMode="decimal"
          placeholder={PLACEHOLDERS[value.format]}
          onChange={(e) => onChange({ ...value, value: e.target.value })}
        />
        <select
          aria-label={`${label} format`}
          value={value.format}
          onChange={(e) => onChange({ ...value, format: e.target.value as OddsFormat })}
        >
          <option value="american">American</option>
          <option value="decimal">Decimal</option>
          <option value="fractional">Fractional</option>
        </select>
      </div>
    </div>
  )
}
