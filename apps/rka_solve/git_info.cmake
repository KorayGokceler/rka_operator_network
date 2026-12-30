# Writes OUT (rka_build_info.h) from the state of the sources at build time; the file changes only when its content does.
#   cmake -DSOURCE_DIR=... -DOUT=... -DTEMPLATE=... [-DRKA_GIT_COMMIT=... -DRKA_GIT_DIRTY=0|1] -DGIT=... -P git_info.cmake
# Without git or outside a checkout of this repository: commit "unknown", dirty -1.  Builds from exported sources
# (container images) can give both values.
set(commit "unknown")
set(dirty -1)
if(RKA_GIT_COMMIT)
  set(commit "${RKA_GIT_COMMIT}")
  if(RKA_GIT_DIRTY MATCHES "^[01]$")
    set(dirty ${RKA_GIT_DIRTY})
  endif()
elseif(GIT)
  execute_process(COMMAND "${GIT}" -C "${SOURCE_DIR}" rev-parse --show-toplevel HEAD
                  OUTPUT_VARIABLE out RESULT_VARIABLE rc ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(rc EQUAL 0 AND out MATCHES "^(.+)\n([0-9a-f]+)$")
    set(head "${CMAKE_MATCH_2}")
    # not some other repository that happens to contain an unpacked copy of the sources
    file(REAL_PATH "${CMAKE_MATCH_1}" top)
    file(REAL_PATH "${SOURCE_DIR}" src)
    if(top STREQUAL src)
      set(commit "${head}")
      execute_process(COMMAND "${GIT}" -C "${SOURCE_DIR}" status --porcelain --untracked-files=no
                      OUTPUT_VARIABLE changed RESULT_VARIABLE rc2 ERROR_QUIET)
      if(rc2 EQUAL 0)
        if(changed STREQUAL "")
          set(dirty 0)
        else()
          set(dirty 1)
        endif()
      endif()
    endif()
  endif()
endif()
configure_file("${TEMPLATE}" "${OUT}" @ONLY)
