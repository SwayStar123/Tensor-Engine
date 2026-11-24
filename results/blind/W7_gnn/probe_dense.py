from tensor_engine import format_table

from engine_case import freeze

frozen = freeze()
print(format_table(frozen["rules"]))
