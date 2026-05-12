#!/usr/bin/env bash
# Idempotent provisioning for Sorqua AWS resources.
# Mirrors the userdata pattern: Cognito + DDB + S3 + IAM (role + user) + SES.
# Does NOT create Aurora (not in use), Bedrock model access (account-level grant),
# or external OAuth apps / HIBP key (manual).
#
# Usage:
#   ./provision.sh                  # dry-run: prints planned actions
#   APPLY=1 ./provision.sh          # actually create resources
#
# Configurable via env (defaults shown):
#   PROJECT=sorqua
#   REGION=us-east-1
#   DOMAIN=sorqua.com               # SES domain identity + Cognito callback host
#   GITHUB_REPO=                    # leave empty to skip Amplify app create
#
# Outputs values you need to copy into Amplify env vars to a file:
#   ./.aws-outputs.local            (gitignored — contains secrets)

set -euo pipefail

PROJECT="${PROJECT:-sorqua}"
REGION="${REGION:-us-east-1}"
DOMAIN="${DOMAIN:-sorqua.com}"
APPLY="${APPLY:-0}"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"

OUTPUTS="$(cd "$(dirname "$0")/../.." && pwd)/.aws-outputs.local"

log()  { printf '\033[1;34m[%s]\033[0m %s\n' "$PROJECT" "$*" >&2; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
run()  {
  if [[ "$APPLY" = "1" ]]; then
    "$@"
  else
    printf '\033[2m  would run:\033[0m %s\n' "$*" >&2
  fi
}

# Idempotency helpers: each "ensure_*" function is safe to call repeatedly.

ensure_cognito() {
  local pool_name="${PROJECT}-pool"
  local client_name="${PROJECT}-web"
  local pool_id

  pool_id="$(aws cognito-idp list-user-pools --region "$REGION" --max-results 60 \
    --query "UserPools[?Name=='$pool_name'].Id | [0]" --output text)"

  if [[ "$pool_id" == "None" || -z "$pool_id" ]]; then
    log "Creating Cognito user pool: $pool_name"
    if [[ "$APPLY" = "1" ]]; then
      pool_id="$(aws cognito-idp create-user-pool \
        --region "$REGION" \
        --pool-name "$pool_name" \
        --username-attributes email \
        --auto-verified-attributes email \
        --policies '{"PasswordPolicy":{"MinimumLength":8,"RequireUppercase":true,"RequireLowercase":true,"RequireNumbers":true,"RequireSymbols":false,"TemporaryPasswordValidityDays":7}}' \
        --mfa-configuration OFF \
        --admin-create-user-config '{"AllowAdminCreateUserOnly":false}' \
        --query 'UserPool.Id' --output text)"
    else
      pool_id="us-east-1_DRYRUN"
    fi
  else
    log "Cognito user pool exists: $pool_name ($pool_id)"
  fi

  local client_id client_secret
  client_id="$(aws cognito-idp list-user-pool-clients --user-pool-id "$pool_id" --region "$REGION" \
    --query "UserPoolClients[?ClientName=='$client_name'].ClientId | [0]" --output text 2>/dev/null || echo None)"

  if [[ "$client_id" == "None" || -z "$client_id" ]]; then
    log "Creating Cognito app client (with secret): $client_name"
    if [[ "$APPLY" = "1" ]]; then
      client_id="$(aws cognito-idp create-user-pool-client \
        --region "$REGION" \
        --user-pool-id "$pool_id" \
        --client-name "$client_name" \
        --generate-secret \
        --explicit-auth-flows ALLOW_REFRESH_TOKEN_AUTH ALLOW_USER_PASSWORD_AUTH ALLOW_USER_SRP_AUTH \
        --callback-urls "http://localhost:3000/api/auth/callback/cognito" "https://${DOMAIN}/api/auth/callback/cognito" \
        --logout-urls "http://localhost:3000" "https://${DOMAIN}" \
        --allowed-o-auth-flows code \
        --allowed-o-auth-scopes email openid profile \
        --allowed-o-auth-flows-user-pool-client \
        --query 'UserPoolClient.ClientId' --output text)"
    fi
  else
    log "Cognito client exists: $client_name ($client_id)"
  fi

  if [[ "$APPLY" = "1" ]]; then
    client_secret="$(aws cognito-idp describe-user-pool-client --user-pool-id "$pool_id" --client-id "$client_id" --region "$REGION" \
      --query 'UserPoolClient.ClientSecret' --output text)"

    {
      echo "AUTH_COGNITO_ID=$client_id"
      echo "AUTH_COGNITO_SECRET=$client_secret"
      echo "AUTH_COGNITO_ISSUER=https://cognito-idp.${REGION}.amazonaws.com/${pool_id}"
    } >> "$OUTPUTS"
  fi
}

ensure_dynamodb() {
  local table="${PROJECT}-data-inventory"
  if aws dynamodb describe-table --region "$REGION" --table-name "$table" >/dev/null 2>&1; then
    log "DynamoDB table exists: $table"
    return
  fi
  log "Creating DynamoDB table: $table"
  run aws dynamodb create-table \
    --region "$REGION" \
    --table-name "$table" \
    --billing-mode PAY_PER_REQUEST \
    --attribute-definitions \
      AttributeName=PK,AttributeType=S \
      AttributeName=SK,AttributeType=S \
      AttributeName=GSI1PK,AttributeType=S \
      AttributeName=GSI1SK,AttributeType=S \
    --key-schema AttributeName=PK,KeyType=HASH AttributeName=SK,KeyType=RANGE \
    --global-secondary-indexes \
      'IndexName=GSI1,KeySchema=[{AttributeName=GSI1PK,KeyType=HASH},{AttributeName=GSI1SK,KeyType=RANGE}],Projection={ProjectionType=ALL}'

  if [[ "$APPLY" = "1" ]]; then
    echo "DYNAMODB_TABLE=$table" >> "$OUTPUTS"
  fi
}

ensure_s3() {
  local bucket="${PROJECT}-emails"
  if aws s3api head-bucket --bucket "$bucket" 2>/dev/null; then
    log "S3 bucket exists: $bucket"
    return
  fi
  log "Creating S3 bucket: $bucket"
  # us-east-1 requires no LocationConstraint
  if [[ "$REGION" = "us-east-1" ]]; then
    run aws s3api create-bucket --bucket "$bucket" --region "$REGION"
  else
    run aws s3api create-bucket --bucket "$bucket" --region "$REGION" \
      --create-bucket-configuration "LocationConstraint=$REGION"
  fi
  run aws s3api put-bucket-encryption --bucket "$bucket" \
    --server-side-encryption-configuration '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
  run aws s3api put-public-access-block --bucket "$bucket" \
    --public-access-block-configuration 'BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true'
}

# IAM policy doc reused by both the SSR role and the app user.
# Bedrock InvokeModel is included up front so we don't have to re-edit later
# even though Aurora isn't provisioned yet.
app_policy_doc() {
  cat <<JSON
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["ses:SendEmail", "ses:SendRawEmail"],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
      "Resource": "arn:aws:logs:*:*:*"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:DeleteObject"],
      "Resource": [
        "arn:aws:s3:::${PROJECT}-emails",
        "arn:aws:s3:::${PROJECT}-emails/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": [
        "dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem",
        "dynamodb:DeleteItem", "dynamodb:Query", "dynamodb:Scan",
        "dynamodb:BatchGetItem", "dynamodb:BatchWriteItem"
      ],
      "Resource": [
        "arn:aws:dynamodb:${REGION}:${ACCOUNT_ID}:table/${PROJECT}-data-inventory",
        "arn:aws:dynamodb:${REGION}:${ACCOUNT_ID}:table/${PROJECT}-data-inventory/index/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": [
        "cognito-idp:ListUsers",
        "cognito-idp:AdminGetUser",
        "cognito-idp:AdminCreateUser",
        "cognito-idp:AdminDeleteUser",
        "cognito-idp:AdminResetUserPassword",
        "cognito-idp:AdminDisableUser",
        "cognito-idp:AdminEnableUser",
        "cognito-idp:AdminSetUserPassword",
        "cognito-idp:AdminConfirmSignUp",
        "cognito-idp:AdminUpdateUserAttributes"
      ],
      "Resource": "arn:aws:cognito-idp:${REGION}:${ACCOUNT_ID}:userpool/*"
    },
    {
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel"],
      "Resource": "arn:aws:bedrock:${REGION}::foundation-model/amazon.titan-embed-text-v2:0"
    }
  ]
}
JSON
}

ensure_iam_role() {
  local project_capitalized
  project_capitalized="$(printf '%s' "$PROJECT" | awk '{print toupper(substr($0,1,1)) substr($0,2)}')"
  local role="Amplify${project_capitalized}SSR"
  if aws iam get-role --role-name "$role" >/dev/null 2>&1; then
    log "IAM role exists: $role"
  else
    log "Creating IAM role: $role"
    run aws iam create-role --role-name "$role" \
      --assume-role-policy-document '{
        "Version": "2012-10-17",
        "Statement": [{
          "Effect": "Allow",
          "Principal": {"Service": "amplify.amazonaws.com"},
          "Action": "sts:AssumeRole"
        }]
      }'
  fi
  log "Attaching inline policy: ${PROJECT}-app-access (role)"
  if [[ "$APPLY" = "1" ]]; then
    aws iam put-role-policy --role-name "$role" \
      --policy-name "${PROJECT}-app-access" \
      --policy-document "$(app_policy_doc)"
  fi
}

ensure_iam_user() {
  local user="${PROJECT}-app"
  if aws iam get-user --user-name "$user" >/dev/null 2>&1; then
    log "IAM user exists: $user"
  else
    log "Creating IAM user: $user"
    run aws iam create-user --user-name "$user"
  fi
  log "Attaching inline policy: ${PROJECT}-app-access (user)"
  if [[ "$APPLY" = "1" ]]; then
    aws iam put-user-policy --user-name "$user" \
      --policy-name "${PROJECT}-app-access" \
      --policy-document "$(app_policy_doc)"

    # Create an access key only if the user has none.
    local key_count
    key_count="$(aws iam list-access-keys --user-name "$user" --query 'length(AccessKeyMetadata)' --output text)"
    if [[ "$key_count" = "0" ]]; then
      log "Creating access key for $user"
      local key_json
      key_json="$(aws iam create-access-key --user-name "$user")"
      {
        echo "SES_ACCESS_KEY_ID=$(echo "$key_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["AccessKey"]["AccessKeyId"])')"
        echo "SES_SECRET_ACCESS_KEY=$(echo "$key_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["AccessKey"]["SecretAccessKey"])')"
        echo "SES_REGION=$REGION"
      } >> "$OUTPUTS"
    else
      warn "IAM user $user already has $key_count access key(s); not creating another. Rotate manually if needed."
    fi
  fi
}

ensure_ses() {
  local existing
  existing="$(aws ses list-identities --region "$REGION" --query "Identities[?@=='$DOMAIN'] | [0]" --output text)"
  if [[ "$existing" != "None" && -n "$existing" ]]; then
    log "SES domain identity exists: $DOMAIN"
  else
    log "Creating SES domain identity: $DOMAIN (you will need to add DNS records)"
    run aws ses verify-domain-identity --region "$REGION" --domain "$DOMAIN"
  fi
  log "Enabling DKIM for $DOMAIN"
  run aws ses verify-domain-dkim --region "$REGION" --domain "$DOMAIN" >/dev/null || true
  if [[ "$APPLY" = "1" ]]; then
    log "Fetch DKIM tokens with: aws ses get-identity-dkim-attributes --identities $DOMAIN --region $REGION"
  fi
}

generate_secrets() {
  # Generate values for the app-level secrets we still need.
  if [[ "$APPLY" = "1" ]]; then
    {
      echo "AUTH_SECRET=$(openssl rand -base64 32)"
      echo "TOKEN_ENCRYPTION_KEY=$(openssl rand -hex 32)"
    } >> "$OUTPUTS"
  fi
}

main() {
  log "Account: $ACCOUNT_ID  Region: $REGION  Project: $PROJECT  Domain: $DOMAIN"
  if [[ "$APPLY" != "1" ]]; then
    warn "Dry run. Re-run with APPLY=1 to actually create resources."
  else
    : > "$OUTPUTS"
    echo "# Sorqua AWS provision output ($(date -u +%FT%TZ))" > "$OUTPUTS"
    echo "# Copy these into Amplify console env vars. Keep this file private." >> "$OUTPUTS"
    chmod 600 "$OUTPUTS"
  fi

  ensure_cognito
  ensure_dynamodb
  ensure_s3
  ensure_iam_role
  ensure_iam_user
  ensure_ses
  generate_secrets

  if [[ "$APPLY" = "1" ]]; then
    log "Wrote env values for Amplify console to: $OUTPUTS"
  fi
  log "Done. Manual next steps remain — see docs/aws-setup.md."
}

main "$@"
