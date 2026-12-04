define float @sum3(float %a, float %b, float %c) {
  %t = fadd float %a, %b
  %r = fadd float %t, %c
  ret float %r
}
