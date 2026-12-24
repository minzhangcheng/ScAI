import type { CSSProperties, ReactNode } from 'react'
import { FileImage } from 'lucide-react'

/** Shared placeholder for report images that cannot be loaded. */
export function ImageUnavailable({
  message,
  className,
  iconClassName = 'w-10 h-10',
  messageClassName = 'text-sm',
  style,
}: {
  message: ReactNode
  className: string
  iconClassName?: string
  messageClassName?: string
  style?: CSSProperties
}) {
  return (
    <div className={className} style={style}>
      <FileImage className={iconClassName} />
      <span className={messageClassName}>{message}</span>
    </div>
  )
}
