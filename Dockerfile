FROM golang:1.25-alpine AS builder

WORKDIR /app

# 复制 go mod 文件
COPY codefree-api-client/go.mod ./
# go.sum is optional (zero-dependency project)

# 复制源代码
COPY codefree-api-client/ ./

# 编译
RUN CGO_ENABLED=0 GOOS=linux go build -a -installsuffix cgo -o codefree-proxy main.go

# 运行阶段
FROM alpine:3.20

RUN apk --no-cache add ca-certificates wget tzdata

WORKDIR /app

COPY --from=builder /app/codefree-proxy .

EXPOSE 8016

CMD ["./codefree-proxy", "-mode", "server", "-port", "8016", "-api-key", "kuzwa9-kixpof-pyPrib"]
