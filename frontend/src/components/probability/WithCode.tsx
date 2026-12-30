/** Text from the API with `commands` in backticks, shown as code. */
export default function WithCode({ text }: { text: string }) {
  // Splitting on the backticks puts the commands at the odd positions.
  return text.split('`').map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))
}
