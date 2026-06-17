FROM golang:1.26-alpine AS builder

WORKDIR /build
COPY go.mod ./
COPY main.go ./

RUN go build -o codefree-api-client .

FROM alpine:3.21

RUN apk add --no-cache curl ca-certificates

WORKDIR /app
COPY --from=builder /build/codefree-api-client .

EXPOSE 8016

CMD ["./codefree-api-client", "-mode", "server", "-port", "8016"]
