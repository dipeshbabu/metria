define float @scale(float %x) {
  %r = fadd float %x, %x
  ret float %r
}
