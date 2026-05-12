import { DynamoDBClient } from "@aws-sdk/client-dynamodb";
import { DynamoDBDocumentClient } from "@aws-sdk/lib-dynamodb";

const TABLE = process.env.DYNAMODB_TABLE || "sorqua-data-inventory";

export function getDynamoDBClient() {
  const client = new DynamoDBClient({
    region: process.env.SES_REGION || "us-east-1",
    credentials: {
      accessKeyId: process.env.SES_ACCESS_KEY_ID!,
      secretAccessKey: process.env.SES_SECRET_ACCESS_KEY!,
    },
  });
  return DynamoDBDocumentClient.from(client);
}

export { TABLE };
