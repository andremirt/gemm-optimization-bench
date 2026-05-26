{{- define "optimization-bench.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "optimization-bench.fullname" -}}
{{- printf "%s-%s" .Release.Name (include "optimization-bench.name" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}