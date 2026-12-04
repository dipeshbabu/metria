define float @sum3(float %a, float %b, float %c) {
  %t = fadd float %b, %c
  %r = fadd float %a, %t
  ret float %r
}
