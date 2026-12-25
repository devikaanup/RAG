FROM node:22-alpine AS build

WORKDIR /app
COPY package.json ./
RUN npm install

COPY index.html vite.config.ts tsconfig.json ./
COPY src/ ./src/
RUN npm run build

FROM nginx:alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 5173
CMD ["nginx", "-g", "daemon off;"]
