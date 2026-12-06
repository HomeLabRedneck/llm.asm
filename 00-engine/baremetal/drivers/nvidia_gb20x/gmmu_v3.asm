%include "drivers/nvidia_ga10x/r610_structs.inc"
; drivers/nvidia_gb20x/gmmu_v3.asm - Hopper/Blackwell GMMU ver3 page tables
; (6 levels, 57-bit VA) behind the same API as gmmu_v2.asm.
;
; Levels (kgmmuFmtInitLevels_GH10X): PD0 VA[56] (2 entries), PD1 [55:47],
; PD2 [46:38], PD3 [37:29], PD4 [28:21] dual 16-byte PDE, PT [20:12].
; Entry layouts (dev_mmu.h NV_MMU_VER3_*):
;   PDE      : bit0=0, APERTURE[2:1], PCF[5:3], ADDRESS[51:12] (= PA, 4K aligned)
;   dual PDE : big half qword 0 (same layout), small half qword 1 (same layout)
;   PTE      : VALID[0]=1, APERTURE[2:1] (0 vidmem, 2 coherent sysmem),
;              PCF[7:3], KIND[11:8], ADDRESS[51:12]
; A 2 MiB page is a PTE stored in the dual PDE's big half.
;
; Arena descriptor (six qwords): CPU address, table DMA base, page capacity,
; pages used, table aperture (1 vidmem, 2 coherent sysmem), pointer policy
; (unused here). Page zero is PD0.

%define V3_ADDR_MASK        0x000ffffffffff000
%define V3_PTE_FLAGS_CACHED   ((0x10<<3) | (6<<8))   ; REGULAR_RW_ATOMIC_CACHED_ACD, GENERIC kind
%define V3_PTE_FLAGS_UNCACHED ((0x11<<3) | (6<<8))   ; REGULAR_RW_ATOMIC_UNCACHED_ACD
%define V3_PTE_FLAGS_PRIV   ((0x12<<3) | (6<<8))   ; PRIVILEGE_RW_ATOMIC_CACHED_ACD
%define V3_PDE_SYS          ((2<<1) | (3<<3))        ; SYS_COHERENT, VALID_UNCACHED_ATS_NOT_ALLOWED
%define V3_PDE_VID          ((1<<1) | (2<<3))        ; VIDEO_MEMORY, VALID_CACHED_ATS_NOT_ALLOWED

api gmmu_init
    mov r8,[rdi+16]
    test r8,r8
    jz .bad
    test qword [rdi+8],4095
    jnz .bad
    mov rax,[rdi+32]
    cmp rax,1
    je .ok
    cmp rax,2
    jne .bad
.ok:
    mov qword [rdi+24],1
    mov rdi,[rdi]
    xor eax,eax
    mov ecx,512
    rep stosq
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; map(ctx, VA, PA, leaf shift 12/21, aperture 0/2, volatile 0/1).
api gmmu_map
    mov rax,rsi
    shr rax,57
    jnz gmmu_bad
    cmp ecx,12
    je .size
    cmp ecx,21
    jne gmmu_bad
.size:
    mov eax,1
    shl eax,cl
    dec eax
    mov r10,rsi
    or r10,rdx
    test r10,rax
    jnz gmmu_bad
    cmp r9d,2
    ja gmmu_bad
    mov rax,rdx
    shr rax,52
    jnz gmmu_bad
    test r8d,r8d
    jz .ap_ok
    cmp r8d,2
    jne gmmu_bad
.ap_ok:
    ; r8 = PTE: VALID | APERTURE<<1 | PCF/KIND | PA
    lea r8,[r8*2+1]
    mov eax,V3_PTE_FLAGS_CACHED
    test r9d,r9d
    jz .pcf
    mov eax,V3_PTE_FLAGS_UNCACHED
    cmp r9d,2
    jne .pcf
    mov eax,V3_PTE_FLAGS_PRIV
.pcf:
    or r8,rax
    or r8,rdx
    mov r9d,ecx                         ; leaf shift
    mov r10,[rdi]                       ; PD0 (CPU)
    mov ecx,56
.level:
    mov rax,rsi
    shr rax,cl
    cmp ecx,21
    je .dual
    cmp ecx,56
    jne .wide
    and eax,1
    jmp .entry
.wide:
    and eax,511
.entry:
    lea r11,[r10+rax*8]
    jmp .pointer
.dual:
    and eax,255
    shl eax,4
    lea r11,[r10+rax]
    test byte [r11],1                   ; already a 2 MiB leaf
    jnz gmmu_bad
    cmp r9d,21
    jne .small
    cmp qword [r11],0
    jne gmmu_bad
    cmp qword [r11+8],0
    jne gmmu_bad
    mov [r11],r8
    jmp .ok
.small:
    add r11,8
.pointer:
    mov rax,[r11]
    test rax,rax
    jnz .existing
    mov rax,[rdi+24]
    cmp rax,[rdi+16]
    jae gmmu_bad
    inc qword [rdi+24]
    shl rax,12
    mov r10,[rdi]
    add r10,rax                         ; new table (CPU)
    add rax,[rdi+8]                     ; new table (DMA)
    push rcx
    push rdi
    push rax
    mov rdi,r10
    xor eax,eax
    mov ecx,512
    rep stosq
    pop rax
    pop rdi
    pop rcx
    cmp qword [rdi+32],2
    je .sys_pde
    or rax,V3_PDE_VID
    jmp .link
.sys_pde:
    or rax,V3_PDE_SYS
.link:
    mov [r11],rax
    jmp .descend
.existing:
    call gmmu_table
    jc gmmu_bad
.descend:
    cmp ecx,21
    je .pte
    sub ecx,9
    cmp ecx,20
    jne .level
    inc ecx
    jmp .level
.pte:
    mov rax,rsi
    shr rax,12
    and eax,511
    cmp qword [r10+rax*8],0
    jne gmmu_bad
    mov [r10+rax*8],r8
.ok:
    mov eax,1
    ret
gmmu_bad:
    xor eax,eax
    ret

; Decode and bound a child table pointer (rax = PDE) against this arena -> r10.
gmmu_table:
    test al,1
    jnz .bad
    mov edx,eax
    shr edx,1
    and edx,3
    cmp rdx,[rdi+32]
    jne .bad
    mov rdx,V3_ADDR_MASK
    and rax,rdx
    sub rax,[rdi+8]
    jc .bad
    mov rdx,rax
    shr rdx,12
    cmp rdx,[rdi+24]
    jae .bad
    mov r10,[rdi]
    add r10,rax
    clc
    ret
.bad:
    stc
    ret

; walk(ctx, VA, out[3]={PA, aperture, leaf bytes}) -> bool.
api gmmu_walk
    mov rax,rsi
    shr rax,57
    jnz gmmu_bad
    mov r9,rdx
    mov r10,[rdi]
    mov ecx,56
.dir:
    mov rax,rsi
    shr rax,cl
    cmp ecx,56
    jne .wide
    and eax,1
    jmp .get
.wide:
    and eax,511
.get:
    mov rax,[r10+rax*8]
    call gmmu_table
    jc gmmu_bad
    sub ecx,9
    cmp ecx,20
    jne .dir
    mov rax,rsi
    shr rax,21
    and eax,255
    shl eax,4
    add r10,rax
    mov rax,[r10]
    mov ecx,21
    test al,1
    jnz .leaf
    mov rax,[r10+8]
    call gmmu_table
    jc gmmu_bad
    mov rax,rsi
    shr rax,12
    and eax,511
    mov rax,[r10+rax*8]
    mov ecx,12
    test al,1
    jz gmmu_bad
.leaf:
    mov edx,eax
    shr edx,1
    and edx,3
    mov [r9+8],rdx
    mov rdx,V3_ADDR_MASK
    and rax,rdx
    mov edx,1
    shl edx,cl
    mov [r9+16],rdx
    dec edx
    and rsi,rdx
    or rax,rsi
    mov [r9],rax
    mov eax,1
    ret
