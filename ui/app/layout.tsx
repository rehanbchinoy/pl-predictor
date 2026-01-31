import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'Premier League Predictor',
  description: 'Match predictions using ML and odds',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-gray-50 text-gray-900 antialiased">
        <div className="mx-auto max-w-5xl px-4 py-8 sm:px-6 lg:px-8">
          <h1 className="mb-8 text-3xl font-bold text-gray-900">
            Premier League Predictor
          </h1>
          {children}
        </div>
      </body>
    </html>
  )
}
