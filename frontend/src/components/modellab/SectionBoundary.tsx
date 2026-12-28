import { Component, type ReactNode } from 'react'

/**
 * If something inside can't be drawn (say, a results file that was edited by hand), show that here
 * and keep the rest of the page. Without it, one error would blank the whole app. React offers this
 * only as a class.
 */
export default class SectionBoundary extends Component<{ name: string; children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <p className="error banner">
        The results of {this.props.name} can’t be shown. Their file may be damaged or from another version of the app.
      </p>
    )
  }
}
