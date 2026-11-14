Old prompt blocks, kept for one-line rollback.

Rolling back the prompt text is copying a file from here. Rolling back the
code that read it is one command, since these are committed files:

    git checkout HEAD -- llm/client.py llm/agent.py gaming/minecraft


Nothing in this folder is loaded at runtime:
  - the character loader only scans avatar/<character>/ (avatar/historia)
  - the system-note loader only scans avatar/system/

Files
  09-tool_guideline.txt   the dead guideline file (never loaded: the marker
                          "toolguideline" did not match "09-tool_guideline.txt").
                          Kept because it shows where "override all other
                          instructions" used to sit.
  TOOL_CALL_FORMAT_INSTRUCTION.txt
                          the 2158-char shouting block that llm/client.py used
                          to append on every request while tools were live.
  minecraft_command_rules.txt
                          the "MINECRAFT RULES (MANDATORY ...)" block that
                          gaming/minecraft/prompt.py used to build, including
                          the inline-command rules that never worked
                          (max_commands: 0 means mindcraft ignores commands
                          written into chat).
